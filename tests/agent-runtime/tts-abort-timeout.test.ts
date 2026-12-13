import { setDeploymentConfigForTests } from '@/lib/server/model-config/runtime';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AudioProviderError } from '@/lib/audio/provider-error';
import { TTSRequestTimeoutError } from '@/lib/audio/tts-providers';
import { buildCourseAudioAndDeckTools } from '@/lib/server/agent-runtime/course-edit/tools';
import type { CourseStore } from '@/lib/server/agent-runtime/course-tools';
import { synthesizeSceneNarration } from '@/lib/server/agent-runtime/scene-tts';
import { ModelAuthorizationError } from '@/lib/server/model-config/model-authorization';
import type { Scene } from '@/lib/types/stage';

const mocks = vi.hoisted(() => ({
  providers: vi.fn(),
  persist: vi.fn(),
  fetch: vi.fn(),
}));

// The provider adapters now issue requests through undici's fetch (with a
// pinned dispatcher) rather than the Next-patched global, so the hung transport
// stands in for undici.
vi.mock('undici', async (importOriginal) => {
  const actual = await importOriginal<typeof import('undici')>();
  return { ...actual, fetch: mocks.fetch };
});

vi.mock('@/lib/server/provider-config', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/server/provider-config')>()),
  resolveTTSModel: () => '',
}));
// The tts slot resolves to a managed OpenAI TTS provider at a gateway.
vi.mock('@/lib/server/model-config/media', async (original) => ({
  ...(await original<typeof import('@/lib/server/model-config/media')>()),
  serverMediaConnection: async () => mocks.providers(),
}));

vi.mock('@/lib/server/classroom-media-bytes', () => ({
  persistClassroomMediaBytes: mocks.persist,
}));

const scene = {
  id: 'scene-a',
  stageId: 'stage-a',
  order: 1,
  title: 'A',
  type: 'slide',
  content: { type: 'slide' },
  actions: [{ id: 'speech-a', type: 'speech', text: 'Hello' }],
} as Scene;

/**
 * A provider transport that never settles on its own: it only rejects when the
 * request's AbortSignal aborts (the per-request timeout or the caller's
 * cancel), which is exactly how a real hung fetch behaves once the request
 * carries the signal. Records every request signal so tests can assert the
 * underlying request was actually aborted.
 */
function hungTransport(captured: AbortSignal[]) {
  mocks.fetch.mockImplementation(async (_input, init) => {
    const signal = (init as RequestInit | undefined)?.signal;
    if (signal) captured.push(signal);
    return new Promise<Response>((_resolve, reject) => {
      if (signal?.aborted) reject(signal.reason);
      else signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
    });
  });
  return mocks.fetch;
}

function narration() {
  const doc = {
    stage: { id: 'stage-a', name: 'A', generatedAgentConfigs: [] },
    scenes: [structuredClone(scene)],
  };
  doc.scenes[0].actions!.push({ type: 'speech', id: 'speech-b', text: 'Bye' });
  const store = {
    loadDocument: vi.fn(async () => structuredClone(doc)),
    mutateScene: vi.fn(
      async (_stageId: string, _sceneId: string, mutate: (current: Scene) => Scene | null) => {
        const next = mutate(structuredClone(doc.scenes[0]));
        if (next) doc.scenes[0] = next;
        return next !== null;
      },
    ),
    putScene: vi.fn(),
  };
  const onCheckpoint = vi.fn();
  const tool = buildCourseAudioAndDeckTools({
    store: store as unknown as CourseStore,
    onCheckpoint,
    stageAccess: async () => ({ kind: 'owned' }),
  }).find((entry) => entry.name === 'generate_tts')!;
  const run = (signal?: AbortSignal) =>
    tool.execute('call-1', { stageId: 'stage-a', order: 1 } as never, signal);
  mocks.fetch.mockResolvedValueOnce(
    new Response('audio', { headers: { 'Content-Type': 'audio/mpeg' } }),
  );
  return { doc, store, onCheckpoint, run };
}

describe('TTS abort propagation and per-request timeout', () => {
  beforeEach(() => {
    setDeploymentConfigForTests({
      layer: {
        source: 'deployment',
        config: {
          providers: {
            'openai-tts': { preset: 'openai-tts', apiKey: 'sk-test', models: ['gpt-4o-mini-tts'] },
          },
        },
      },
      legacy: false,
      notices: [],
    });
    mocks.providers.mockReset();
    mocks.persist.mockReset();
    mocks.fetch.mockReset();
    mocks.providers.mockReturnValue({
      providerId: 'openai-tts',
      apiKey: 'sk-test',
      baseUrl: 'https://gw.example.com/v1',
      managed: true,
      userEndpoint: false,
      origin: 'configuration',
    });
    mocks.persist.mockResolvedValue('https://openmaic.test/audio.mp3');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('rejects at the per-request timeout with the retryable error when the provider hangs', async () => {
    const previous = process.env.TTS_REQUEST_TIMEOUT_MS;
    process.env.TTS_REQUEST_TIMEOUT_MS = '80';
    const captured: AbortSignal[] = [];
    hungTransport(captured);
    try {
      const error = await synthesizeSceneNarration({
        scene: structuredClone(scene),
        force: false,
      }).catch((err: unknown) => err);

      // The hung provider fails the tool call with a clear timeout error
      // advising against blind retries instead of wedging the session.
      expect(error).toBeInstanceOf(TTSRequestTimeoutError);
      expect(String(error)).toContain('timed out');
      expect(String(error)).not.toContain('Retry the tool call');
      expect(String(error)).toContain('TTS_REQUEST_TIMEOUT_MS');
      expect(mocks.persist).not.toHaveBeenCalled();
      // The underlying request was aborted by the timeout bound.
      expect(captured).toHaveLength(1);
      expect(captured[0]?.aborted).toBe(true);
    } finally {
      if (previous === undefined) delete process.env.TTS_REQUEST_TIMEOUT_MS;
      else process.env.TTS_REQUEST_TIMEOUT_MS = previous;
      mocks.fetch.mockReset();
    }
  });

  it('aborts the in-flight provider request and rejects when the caller signal aborts', async () => {
    const captured: AbortSignal[] = [];
    hungTransport(captured);
    const controller = new AbortController();

    const promise = synthesizeSceneNarration({
      scene: structuredClone(scene),
      force: false,
      signal: controller.signal,
    });

    // Wait until the provider request is actually in flight, then cancel.
    await vi.waitFor(() => expect(captured).toHaveLength(1));
    controller.abort();

    await expect(promise).rejects.toThrow(/aborted/i);
    expect(captured[0]?.aborted).toBe(true);
    expect(mocks.persist).not.toHaveBeenCalled();
    mocks.fetch.mockReset();
  });

  it('saves completed lines before rethrowing the timeout and skips them on the next run', async () => {
    const { doc, store, onCheckpoint, run } = narration();
    const timeout = new TTSRequestTimeoutError('test', 'timed out');
    mocks.fetch.mockImplementationOnce(async () => {
      doc.scenes[0].title = 'Edited';
      doc.scenes[0].actions!.reverse();
      throw timeout;
    });
    await expect(run()).rejects.toBe(timeout);
    expect(store.mutateScene).toHaveBeenCalledWith('stage-a', 'scene-a', expect.any(Function));
    expect(store.putScene).not.toHaveBeenCalled();
    expect(onCheckpoint).toHaveBeenCalledWith(expect.objectContaining({ title: 'Edited' }));
    expect(doc.scenes[0].actions).toEqual([
      { type: 'speech', id: 'speech-b', text: 'Bye' },
      {
        type: 'speech',
        id: 'speech-a',
        text: 'Hello',
        audioId: 'https://openmaic.test/audio.mp3',
        audioUrl: 'https://openmaic.test/audio.mp3',
      },
    ]);
    mocks.fetch.mockResolvedValueOnce(
      new Response('bye', { headers: { 'Content-Type': 'audio/mpeg' } }),
    );
    await expect(run()).resolves.toMatchObject({ details: { generated: 1, skipped: 1 } });
    expect(mocks.fetch).toHaveBeenCalledTimes(3);
  });

  it.each([
    { text: 'New narration' },
    { speed: 1.5 },
    { voice: 'new-voice' },
    { audioId: 'uploaded' },
    { audioUrl: 'uploaded.wav' },
    { audioInvalidated: true },
  ])('preserves edits to a completed line on provider timeout (%o)', async (edit) => {
    const { doc, store, onCheckpoint, run } = narration();
    const timeout = new AudioProviderError('UPSTREAM_TIMEOUT', 504, 'timeout');
    mocks.fetch.mockImplementationOnce(async () => {
      Object.assign(doc.scenes[0].actions![0], edit);
      throw timeout;
    });
    await expect(run()).rejects.toBe(timeout);
    expect(store.mutateScene).toHaveBeenCalledOnce();
    expect(doc.scenes[0].actions![0]).toMatchObject(edit);
    expect(store.putScene).not.toHaveBeenCalled();
    expect(onCheckpoint).not.toHaveBeenCalled();
  });

  it('does not write completed lines when the model is unauthorized', async () => {
    const { store, run } = narration();
    const denied = new ModelAuthorizationError();
    mocks.fetch.mockRejectedValueOnce(denied);
    await expect(run()).rejects.toBe(denied);
    expect(store.mutateScene).not.toHaveBeenCalled();
    expect(store.putScene).not.toHaveBeenCalled();
  });

  it('keeps the original timeout if the partial write fails', async () => {
    const { store, onCheckpoint, run } = narration();
    const timeout = new TTSRequestTimeoutError('test', 'timed out');
    mocks.fetch.mockRejectedValueOnce(timeout);
    store.mutateScene.mockRejectedValueOnce(new Error('write failed'));
    await expect(run()).rejects.toBe(timeout);
    expect(store.mutateScene).toHaveBeenCalledOnce();
    expect(store.putScene).not.toHaveBeenCalled();
    expect(onCheckpoint).not.toHaveBeenCalled();
  });

  it('generate_tts returns the interrupted shape when cancelled mid-synthesis', async () => {
    const captured: AbortSignal[] = [];
    const { store, run } = narration();
    hungTransport(captured);
    const controller = new AbortController();
    const promise = run(controller.signal);

    await vi.waitFor(() => expect(captured).toHaveLength(1));
    controller.abort();

    // The tool call does not hang and does not report success: it surfaces the
    // interrupted shape, which pi turns into the error tool result the runner
    // persists as "This tool call was interrupted".
    await expect(promise).rejects.toThrow(/aborted/i);
    expect(captured[0]?.aborted).toBe(true);
    expect(mocks.persist).toHaveBeenCalledOnce();
    expect(store.mutateScene).not.toHaveBeenCalled();
    expect(store.putScene).not.toHaveBeenCalled();
    mocks.fetch.mockReset();
  });
});

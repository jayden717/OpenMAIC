import { nanoid } from 'nanoid';
import { Type } from 'typebox';
import type { AgentTool } from '@earendil-works/pi-agent-core';

import type { AppDocumentOutline } from '@/lib/document-store/persistence-types';
import { createLogger } from '@/lib/logger';
import type { LegacySpeechAction } from '@/lib/types/action';
import type { Scene } from '@/lib/types/stage';
import { matchOutlineEntries } from '../course-outline-union';
import { putSceneBringingCurrent } from '../document-writes';
import { createBlankScene } from './apply';
import type { CourseStore, CourseToolDeps } from '../course-tools';
import { COURSE_STAGE_ID_DESCRIPTION } from '../course-stage';
import type { OwnerScopedDocumentStore } from '../owner-scoped-documents';
import {
  describeNarrationVoice,
  formatTtsFailureTally,
  isSceneTtsTimeout,
  synthesizeSceneNarration,
} from '../scene-tts';
import { runStageMutation } from '../mutation-fence';

const log = createLogger('GenerateTts');

const Target = {
  stageId: Type.String({ description: COURSE_STAGE_ID_DESCRIPTION }),
  sceneId: Type.Optional(Type.String()),
  order: Type.Optional(Type.Integer({ minimum: 1 })),
};

const GenerateTtsParams = Type.Object({
  ...Target,
  force: Type.Optional(Type.Boolean()),
});

const DeckParams = Type.Object({
  stageId: Type.String({ description: COURSE_STAGE_ID_DESCRIPTION }),
  op: Type.Union([
    Type.Literal('retitle'),
    Type.Literal('insert'),
    Type.Literal('delete'),
    Type.Literal('reorder'),
  ]),
  sceneId: Type.Optional(Type.String()),
  order: Type.Optional(Type.Integer({ minimum: 1 })),
  title: Type.Optional(Type.String()),
  type: Type.Optional(
    Type.Union([
      Type.Literal('slide'),
      Type.Literal('quiz'),
      Type.Literal('interactive'),
      Type.Literal('pbl'),
    ]),
  ),
  atOrder: Type.Optional(Type.Integer({ minimum: 1 })),
  orderedIds: Type.Optional(Type.Array(Type.String())),
});

function result(text: string, details: Record<string, unknown>, isError = false) {
  return { content: [{ type: 'text' as const, text }], details, ...(isError ? { isError } : {}) };
}

function resolveScene(scenes: readonly Scene[], target: { sceneId?: string; order?: number }) {
  return target.sceneId
    ? scenes.find((scene) => scene.id === target.sceneId)
    : scenes.find((scene) => scene.order === target.order);
}

export function shiftCourseOrders(
  scenes: readonly Scene[],
  outline: AppDocumentOutline | undefined,
  at: number,
  delta: number,
) {
  const shiftedScenes = scenes.map((scene) =>
    scene.order >= at ? { ...scene, order: scene.order + delta } : scene,
  );
  if (!outline?.outlines?.length) return { scenes: shiftedScenes, outline };
  return {
    scenes: shiftedScenes,
    outline: {
      ...outline,
      outlines: outline.outlines
        .map((entry) => (entry.order >= at ? { ...entry, order: entry.order + delta } : entry))
        .sort((a, b) => a.order - b.order),
    },
  };
}

export function renumberCourseOrders(
  scenes: readonly Scene[],
  outline: AppDocumentOutline | undefined,
) {
  const numbered = scenes.map((scene, index) => ({ ...scene, order: index + 1 }));
  if (!outline?.outlines?.length) return { scenes: numbered, outline };
  const matches = matchOutlineEntries(
    [...scenes].sort((a, b) => a.order - b.order),
    outline.outlines,
  );
  const outlines = outline.outlines.flatMap((entry, index) => {
    const scene = numbered.find((candidate) => matches.get(candidate.id) === index);
    return scene ? [{ ...entry, order: scene.order }] : [];
  });
  outlines.sort((a, b) => a.order - b.order);
  return { scenes: numbered, outline: { ...outline, outlines } };
}

export function generateTtsPromptBlock(): string {
  return 'Use generate_tts after narration edits.';
}

/** Only attach completed clips whose narration and previous recording are still current. */
async function recoverTimedOutNarration(
  store: CourseStore & Partial<Pick<OwnerScopedDocumentStore, 'mutateScene'>>,
  stageId: string,
  original: Scene,
  rendered: Scene,
): Promise<Scene | null> {
  if (!store.mutateScene) return null;
  const clips = new Map<string, { before: LegacySpeechAction; audioId: string }>();
  for (const [index, action] of (rendered.actions ?? []).entries()) {
    const before = original.actions?.[index];
    if (action.type !== 'speech' || before?.type !== 'speech' || action.id !== before.id) continue;
    if (action.audioId && action.audioId !== before.audioId) {
      clips.set(action.id, { before, audioId: action.audioId });
    }
  }
  if (!clips.size) return null;

  // A slow provider can take minutes. Merge under the owner store's write lock.
  let saved: Scene | null = null;
  const written = await store.mutateScene(stageId, original.id, (current) => {
    if (!current?.actions) return null;
    let changed = false;
    const actions = current.actions.map((action) => {
      const clip = clips.get(action.id);
      if (action.type !== 'speech' || !clip) return action;
      const { before, audioId } = clip;
      if (
        action.text !== before.text ||
        action.speed !== before.speed ||
        action.voice !== before.voice ||
        action.audioId !== before.audioId ||
        (action as LegacySpeechAction).audioUrl !== before.audioUrl ||
        action.audioInvalidated !== before.audioInvalidated
      ) {
        return action;
      }
      changed = true;
      return { ...action, audioId, audioUrl: audioId };
    });
    saved = changed ? { ...current, actions } : null;
    return saved;
  });
  return written ? saved : null;
}

export function buildCourseAudioAndDeckTools(deps: CourseToolDeps): AgentTool<never, never>[] {
  const generateTts: AgentTool<typeof GenerateTtsParams> & {
    capability: 'tts';
    promptBlock: string;
  } = {
    name: 'generate_tts',
    label: 'Generate narration audio',
    description:
      'Synthesize narration for one persisted page. By default only speech actions without audio are filled; force regenerates all speech audio.',
    parameters: GenerateTtsParams,
    capability: 'tts',
    promptBlock: generateTtsPromptBlock(),
    async execute(_callId, params, signal) {
      const doc = await deps.store.loadDocument(params.stageId);
      const original = resolveScene(doc?.scenes ?? [], params);
      if (!doc || !original) return result('Page not found. Call list_scenes.', {}, true);
      const checkpoint = (page: Scene) => {
        deps.onCheckpoint({
          tool: 'generate_tts',
          stageId: params.stageId,
          sceneId: page.id,
          order: page.order,
          title: page.title,
          sceneType: page.type,
          detail: `narration audio persisted for ${page.id}`,
        });
      };
      // Synthesis stamps each completed speech action in place.
      const scene: Scene = {
        ...original,
        actions: original.actions?.map((action) =>
          action.type === 'speech' ? { ...action } : action,
        ),
      };
      let summary;
      try {
        summary = await (deps.synthesizeTts ?? synthesizeSceneNarration)({
          scene,
          force: params.force ?? false,
          roster: doc.stage.generatedAgentConfigs,
          signal,
          ownerId: deps.ownerId,
        });
      } catch (error) {
        if (!signal?.aborted && isSceneTtsTimeout(error)) {
          try {
            const partial = await runStageMutation(signal, () =>
              recoverTimedOutNarration(deps.store, params.stageId, original, scene),
            );
            if (partial) checkpoint(partial);
          } catch {
            if (!signal?.aborted) log.warn('Could not save completed narration after a timeout.');
          }
        }
        throw error;
      }
      if (!summary.available) {
        return result(
          'No enabled server TTS capability is available. The page was unchanged.',
          {
            sceneId: scene.id,
          },
          true,
        );
      }
      if (summary.changed) {
        await runStageMutation(signal, () =>
          putSceneBringingCurrent(deps.store, params.stageId, scene),
        );
        checkpoint(scene);
      }
      // Name the voice the new lines used, and that kept lines keep their old
      // audio: a count alone cannot show whether a roster voice change landed.
      const notes = [
        summary.voice && summary.generated > 0 ? describeNarrationVoice(summary.voice) : '',
        summary.skipped > 0 && !params.force
          ? `${summary.skipped} line(s) kept their existing audio and voice; pass force to re-synthesize them.`
          : '',
      ].filter(Boolean);
      return result(
        [
          `Narration audio: ${summary.generated} generated, ${summary.skipped} skipped, ${formatTtsFailureTally(summary.failed)}.`,
          ...notes,
        ].join(' '),
        {
          sceneId: scene.id,
          ...summary,
        },
      );
    },
  };

  const editDeck: AgentTool<typeof DeckParams> = {
    name: 'edit_deck',
    label: 'Edit course pages',
    description: 'Retitle, insert, delete, or reorder pages without regenerating their content.',
    parameters: DeckParams,
    async execute(_callId, params, signal) {
      const doc = await deps.store.loadDocument(params.stageId);
      if (!doc) return result('No course document yet. Call create_stage first.', {}, true);
      const scenes = [...doc.scenes].sort((a, b) => a.order - b.order);
      const outline = doc.outline as AppDocumentOutline | undefined;
      if (params.op === 'retitle') {
        const scene = resolveScene(scenes, params);
        if (!scene || !params.title?.trim())
          return result('retitle needs a page and title.', {}, true);
        const next = { ...scene, title: params.title.trim() } as Scene;
        const nextOutline = outline?.outlines?.map((entry) =>
          entry.id === scene.outlineId || entry.order === scene.order
            ? { ...entry, title: next.title }
            : entry,
        );
        await runStageMutation(signal, () =>
          deps.store.saveDocument({
            ...doc,
            scenes: scenes.map((item) => (item.id === scene.id ? next : item)),
            outline: nextOutline ? { ...outline, outlines: nextOutline } : doc.outline,
          }),
        );
        deps.onCheckpoint({
          tool: 'edit_deck',
          stageId: params.stageId,
          sceneId: scene.id,
          detail: `retitled ${scene.id}`,
        });
        return result(`Renamed page to "${next.title}".`, { sceneId: scene.id });
      }
      if (params.op === 'insert') {
        const at = Math.min(params.atOrder ?? scenes.length + 1, scenes.length + 1);
        const shifted = shiftCourseOrders(scenes, outline, at, 1);
        const created = createBlankScene({
          id: `scene-${nanoid(12)}`,
          stageId: params.stageId,
          order: at,
          title: params.title?.trim() || `Page ${at}`,
          type: params.type ?? 'slide',
        });
        await runStageMutation(signal, () =>
          deps.store.saveDocument({
            ...doc,
            scenes: [...shifted.scenes, created].sort((a, b) => a.order - b.order),
            outline: shifted.outline,
          }),
        );
        deps.onCheckpoint({
          tool: 'edit_deck',
          stageId: params.stageId,
          sceneId: created.id,
          order: at,
          detail: `inserted ${created.id}`,
        });
        return result(`Inserted page "${created.title}" at order ${at}.`, {
          sceneId: created.id,
          order: at,
        });
      }
      if (params.op === 'delete') {
        const scene = resolveScene(scenes, params);
        if (!scene) return result('delete needs an existing page.', {}, true);
        const next = renumberCourseOrders(
          scenes.filter((item) => item.id !== scene.id),
          outline,
        );
        await runStageMutation(signal, () =>
          deps.store.saveDocument({ ...doc, scenes: next.scenes, outline: next.outline }),
        );
        deps.onCheckpoint({
          tool: 'edit_deck',
          stageId: params.stageId,
          detail: `deleted ${scene.id}`,
        });
        return result(`Deleted page "${scene.title}".`, { pageCount: next.scenes.length });
      }
      if (!params.orderedIds?.length) return result('reorder needs orderedIds.', {}, true);
      const byId = new Map(scenes.map((scene) => [scene.id, scene]));
      const ordered = params.orderedIds.flatMap((id) => {
        const scene = byId.get(id);
        if (!scene) return [];
        byId.delete(id);
        return [scene];
      });
      ordered.push(...scenes.filter((scene) => byId.has(scene.id)));
      const next = renumberCourseOrders(ordered, outline);
      await runStageMutation(signal, () =>
        deps.store.saveDocument({ ...doc, scenes: next.scenes, outline: next.outline }),
      );
      deps.onCheckpoint({ tool: 'edit_deck', stageId: params.stageId, detail: 'reordered pages' });
      return result('Reordered pages.', {
        pages: next.scenes.map(({ id, order, title }) => ({ id, order, title })),
      });
    },
  };

  return [generateTts, editDeck] as unknown as AgentTool<never, never>[];
}

export const COURSE_AUDIO_DECK_TOOL_NAMES = ['generate_tts', 'edit_deck'] as const;

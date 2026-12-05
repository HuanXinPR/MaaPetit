import { useTranslation } from 'react-i18next';
import { CornerUpLeft } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { getInterfaceLangKey } from '@/i18n';
import { getMxuSpecialTask, isMxuSpecialTask, MXU_GOTO_OPTION_KEY } from '@/types/specialTasks';
import { isPretaskName, resolveCompatTaskDef } from '@/types/pretasks';
import {
  isBackgroundModeEnabled,
  isTaskBackgroundAllowed,
  isTaskCompatible,
} from '@/stores/helpers';
import { isTaskAvailable } from '@/utils/developerTasks';
import { isTaskSelectedForRun } from '@/utils/taskRunFilter';
import type { SelectedTask } from '@/types/interface';

interface GotoOptionEditorProps {
  instanceId: string;
  task: SelectedTask;
  disabled?: boolean;
}

/** 规范化读取 `__MXU_GOTO__` 的选项值 */
export function readGotoOptionValues(task: SelectedTask): {
  targetStep: number;
  targetTaskId: string;
  maxJumps: number;
  waitSeconds: number;
} {
  const opt = task.optionValues[MXU_GOTO_OPTION_KEY];
  const values = opt?.type === 'input' ? opt.values : {};
  const parsedStep = Number.parseInt(String(values.target_step ?? '1'), 10);
  const parsedJumps = Number.parseInt(String(values.max_jumps ?? '0'), 10);
  const parsedWait = Number.parseFloat(String(values.wait_seconds ?? '2'));
  return {
    targetStep: Number.isFinite(parsedStep) ? Math.max(1, Math.min(50, parsedStep)) : 1,
    targetTaskId: String(values.target_task_id ?? '').trim(),
    maxJumps: Number.isFinite(parsedJumps) ? Math.max(0, Math.min(999, parsedJumps)) : 0,
    waitSeconds: Number.isFinite(parsedWait) ? Math.max(0, Math.min(3600, parsedWait)) : 2,
  };
}

/**
 * 虚拟跳转节点（`__MXU_GOTO__`）专用编辑器：
 * 支持动态下拉选择当前配置页任务（写入稳定 `target_task_id` 防止拖拽错位）或直接填 1-based 序号。
 */
export function GotoOptionEditor({ instanceId, task, disabled = false }: GotoOptionEditorProps) {
  const { t } = useTranslation();
  const instance = useAppStore((s) => s.instances.find((i) => i.id === instanceId));
  const projectInterface = useAppStore((s) => s.projectInterface);
  const devMode = useAppStore((s) => s.devMode);
  const globalOptionValues = useAppStore((s) => s.globalOptionValues);
  const selectedControllerName = useAppStore((s) => s.selectedController[instanceId]);
  const selectedResourceName = useAppStore((s) => s.selectedResource[instanceId]);
  const language = useAppStore((s) => s.language);
  const resolveI18nText = useAppStore((s) => s.resolveI18nText);
  const setTaskOptionValue = useAppStore((s) => s.setTaskOptionValue);

  const langKey = getInterfaceLangKey(language);
  const current = readGotoOptionValues(task);
  const controllerName =
    selectedControllerName || instance?.controllerName || projectInterface?.controller[0]?.name;
  const resourceName =
    selectedResourceName || instance?.resourceName || projectInterface?.resource[0]?.name;
  const backgroundMode = isBackgroundModeEnabled(globalOptionValues, projectInterface);

  const normalTasks = (instance?.selectedTasks ?? []).filter(
    (item) =>
      !isPretaskName(item.taskName) &&
      isTaskAvailable(
        projectInterface?.task.find((def) => def.name === item.taskName),
        devMode,
      ),
  );

  // 为所有实际可运行普通任务分配与后端运行队列一致的 1-based 序号（跳过禁用/后台不兼容/控制器资源不兼容项）
  let runSeq = 0;
  const candidates = normalTasks
    .map((item) => {
      const enabledForRun =
        isTaskSelectedForRun(item) &&
        isTaskCompatible(
          resolveCompatTaskDef(projectInterface, item.taskName),
          controllerName,
          resourceName,
        ) &&
        isTaskBackgroundAllowed(item.taskName, backgroundMode);
      const stepNum = enabledForRun ? ++runSeq : null;
      const special = isMxuSpecialTask(item.taskName) ? getMxuSpecialTask(item.taskName) : null;
      const def = special?.taskDef ?? projectInterface?.task.find((d) => d.name === item.taskName);
      const baseLabel = special
        ? t(def?.label || item.taskName)
        : resolveI18nText(def?.label, langKey) || item.taskName;
      const label = item.customName || baseLabel;
      return { id: item.id, stepNum, label, enabledForRun };
    })
    .filter((item) => item.id !== task.id);

  const updateFields = (patch: Partial<Record<string, string>>) => {
    setTaskOptionValue(instanceId, task.id, MXU_GOTO_OPTION_KEY, {
      type: 'input',
      values: {
        target_step: String(current.targetStep),
        target_task_id: current.targetTaskId,
        max_jumps: String(current.maxJumps),
        wait_seconds: String(current.waitSeconds),
        ...patch,
      },
    });
  };

  const matchedCandidate = candidates.find((c) => c.id === current.targetTaskId);
  const isInfinite = current.maxJumps === 0;

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-start gap-1.5 text-text-muted">
        <CornerUpLeft className="w-3.5 h-3.5 mt-0.5 shrink-0 text-accent" />
        <span>{t('specialTask.goto.optionDescription')}</span>
      </div>

      {/* 跳转目标任务下拉选择 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <label className="flex flex-col gap-1">
          <span className="text-text-secondary font-medium">
            {t('specialTask.goto.targetTaskLabel')}
          </span>
          <select
            disabled={disabled}
            value={matchedCandidate ? matchedCandidate.id : ''}
            onChange={(e) => {
              const selectedId = e.target.value;
              if (!selectedId) {
                updateFields({ target_task_id: '' });
                return;
              }
              const target = candidates.find((c) => c.id === selectedId);
              updateFields({
                target_task_id: selectedId,
                ...(target?.stepNum ? { target_step: String(target.stepNum) } : {}),
              });
            }}
            className="px-2.5 py-1.5 rounded-lg bg-bg-secondary border border-border text-text-primary focus:outline-none focus:border-accent disabled:opacity-50"
          >
            <option value="">{t('specialTask.goto.byStepOnly')}</option>
            {candidates.map((c) => (
              <option key={c.id} value={c.id}>
                {c.stepNum ? `#${c.stepNum} ${c.label}` : `(${t('specialTask.goto.disabledTag')}) ${c.label}`}
              </option>
            ))}
          </select>
        </label>

        {/* 目标序号 1..50 */}
        <label className="flex flex-col gap-1">
          <span className="text-text-secondary font-medium">
            {t('specialTask.goto.targetStepLabel')}
          </span>
          <input
            type="number"
            min={1}
            max={50}
            step={1}
            disabled={disabled}
            value={current.targetStep}
            onChange={(e) => {
              const parsed = Number.parseInt(e.target.value, 10);
              const step = Number.isFinite(parsed) ? Math.max(1, Math.min(50, parsed)) : 1;
              const byStep = candidates.find((c) => c.stepNum === step);
              updateFields({
                target_step: String(step),
                target_task_id: byStep ? byStep.id : '',
              });
            }}
            className="px-2.5 py-1.5 rounded-lg bg-bg-secondary border border-border text-text-primary tabular-nums focus:outline-none focus:border-accent disabled:opacity-50"
          />
        </label>
      </div>

      {/* 跳转次数 & 等待秒数 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="flex flex-col gap-1">
          <span className="text-text-secondary font-medium">
            {t('specialTask.goto.maxJumpsLabel')}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={disabled}
              onClick={() => updateFields({ max_jumps: isInfinite ? '3' : '0' })}
              className={`px-2.5 py-1.5 rounded-lg border text-xs transition-colors shrink-0 disabled:opacity-50 ${
                isInfinite
                  ? 'bg-accent/15 border-accent text-accent font-medium'
                  : 'bg-bg-secondary border-border text-text-secondary hover:bg-bg-hover'
              }`}
            >
              {t('specialTask.goto.infinite')}
            </button>
            <input
              type="number"
              min={0}
              max={999}
              step={1}
              disabled={disabled}
              value={current.maxJumps}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                const jumps = Number.isFinite(parsed) ? Math.max(0, Math.min(999, parsed)) : 0;
                updateFields({ max_jumps: String(jumps) });
              }}
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-bg-secondary border border-border text-text-primary tabular-nums focus:outline-none focus:border-accent disabled:opacity-50"
              title={t('specialTask.goto.maxJumpsHint')}
            />
          </div>
        </div>

        <label className="flex flex-col gap-1">
          <span className="text-text-secondary font-medium">
            {t('specialTask.goto.waitSecondsLabel')}
          </span>
          <input
            type="number"
            min={0}
            max={3600}
            step={0.5}
            disabled={disabled}
            value={current.waitSeconds}
            onChange={(e) => {
              const parsed = Number.parseFloat(e.target.value);
              const secs = Number.isFinite(parsed) ? Math.max(0, Math.min(3600, parsed)) : 0;
              updateFields({ wait_seconds: String(secs) });
            }}
            className="px-2.5 py-1.5 rounded-lg bg-bg-secondary border border-border text-text-primary tabular-nums focus:outline-none focus:border-accent disabled:opacity-50"
          />
        </label>
      </div>
    </div>
  );
}

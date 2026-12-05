import type { SelectedTask } from '@/types/interface';

export interface TaskRunFilterOptions {
  /** 从此任务开始运行（保留前置已启用任务以支持 Goto 回跳与外层列表循环，并强制包含该锚点任务） */
  startFromTaskId?: string;
  /** 仅运行指定任务 */
  singleTaskId?: string;
}

/** 判断任务是否应在常规启动时被包含 */
export function isTaskSelectedForRun(task: SelectedTask): boolean {
  return task.enabled || Boolean(task.runOnce);
}

/** 根据运行模式筛选待执行任务 */
export function filterTasksForRun(
  tasks: SelectedTask[],
  options?: TaskRunFilterOptions,
): SelectedTask[] {
  if (options?.singleTaskId) {
    const task = tasks.find((t) => t.id === options.singleTaskId);
    return task ? [task] : [];
  }

  if (options?.startFromTaskId) {
    const anchorExists = tasks.some((t) => t.id === options.startFromTaskId);
    if (!anchorExists) return [];
    // 保留完整已启用任务列表并强制包含锚点，具体起始位置由后端 `start_from_index` 控制，
    // 以便从 #X 启动后遇到 Goto 回跳或开启列表循环时能正确回到 #1。
    return tasks.filter((t) => t.id === options.startFromTaskId || isTaskSelectedForRun(t));
  }

  return tasks.filter(isTaskSelectedForRun);
}

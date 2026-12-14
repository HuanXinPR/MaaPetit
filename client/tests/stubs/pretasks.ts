// Test stub: pretask pseudo-tasks are absent in this harness.
export function getPretaskItems(_pi?: unknown): any[] {
  return [];
}
export function buildPretaskDef(..._args: unknown[]): any {
  return {};
}
export function pretaskName(item: any): string {
  return String(item?.name ?? item ?? '');
}
export function isPretaskName(_name: string): boolean {
  return false;
}
export function getPretaskItem(_pi: unknown, _name: string): any {
  return undefined;
}
// Mirror the real resolver for non-pretask names: look the task up on the
// project interface instead of returning the interface itself.
export function resolveCompatTaskDef(pi?: any, taskName?: string): any {
  if (!pi || typeof taskName !== 'string') return undefined;
  return (pi.task ?? []).find((task: any) => task?.name === taskName);
}

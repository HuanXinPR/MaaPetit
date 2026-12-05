import { create } from 'zustand';
import { invoke } from '@tauri-apps/api/core';
import { isTauri } from '@/utils/paths';
import { apiGet } from '@/utils/backendApi';

export interface AccountView {
  account_key?: string | null;
  uid?: string | null;
  observations?: Record<string, unknown>;
  tasks: Record<string, {
    period: string;
    items: Record<string, { outcome: string; confirmed_at: string; summary?: string }>;
  }>;
}

export const PETIT_DAILY_RESET_HOUR = 6;
export const PETIT_CROP_PRICE_HOURS = [12, 20] as const;

export function petitServerDayKey(now = Date.now()): string {
  const date = new Date(now);
  const anchor = new Date(date);
  anchor.setHours(PETIT_DAILY_RESET_HOUR, 0, 0, 0);
  if (date < anchor) {
    anchor.setDate(anchor.getDate() - 1);
  }
  const yyyy = anchor.getFullYear();
  const mm = String(anchor.getMonth() + 1).padStart(2, '0');
  const dd = String(anchor.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

export function formatCountdownMs(ms: number): string {
  const totalMinutes = Math.max(0, Math.ceil(ms / 60000));
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return hours > 0 ? `${hours}时${String(minutes).padStart(2, '0')}分` : `${minutes}分`;
}

export function nextDailyResetCountdown(now = Date.now()): string {
  const date = new Date(now);
  const next = new Date(date);
  next.setHours(PETIT_DAILY_RESET_HOUR, 0, 0, 0);
  if (date >= next) {
    next.setDate(next.getDate() + 1);
  }
  return formatCountdownMs(next.getTime() - now);
}

export function cropMarketWindowInfo(now = Date.now()): { label: string; nextLabel: string; countdown: string } {
  const date = new Date(now);
  const hour = date.getHours();
  if (hour >= 20 || hour < PETIT_DAILY_RESET_HOUR) {
    const next = new Date(date);
    next.setHours(PETIT_DAILY_RESET_HOUR, 0, 0, 0);
    if (hour >= 20) next.setDate(next.getDate() + 1);
    return { label: '晚市', nextLabel: '06:00 早市', countdown: formatCountdownMs(next.getTime() - now) };
  }
  if (hour >= 12) {
    const next = new Date(date);
    next.setHours(20, 0, 0, 0);
    return { label: '午市', nextLabel: '20:00 晚市', countdown: formatCountdownMs(next.getTime() - now) };
  }
  const next = new Date(date);
  next.setHours(12, 0, 0, 0);
  return { label: '早市', nextLabel: '12:00 午市', countdown: formatCountdownMs(next.getTime() - now) };
}

export function petitDailyProgress(
  data: AccountView | null,
  now = Date.now(),
): Record<string, { outcome: string; confirmed_at: string; summary?: string }> {
  const record = data?.tasks?.petit_daily;
  if (!record || record.period !== petitServerDayKey(now) || !record.items) {
    return {};
  }
  return record.items;
}

let pending: Promise<AccountView> | null = null;
export const useAccountStateStore = create<{
  data: AccountView | null; error: string | null; loading: boolean;
  refresh: () => Promise<AccountView>;
}>((set) => ({
  data: null, error: null, loading: false,
  refresh: () => {
    if (pending) return pending;
    set({ loading: true });
    pending = (isTauri() ? invoke<AccountView>('get_account_state') : apiGet<AccountView>('/account-state'))
      .then((data) => { set({ data, error: null }); return data; })
      .catch((error: unknown) => { set({ error: String(error), data: null }); throw error; })
      .finally(() => { pending = null; set({ loading: false }); });
    return pending;
  },
}));

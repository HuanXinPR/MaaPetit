import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { DialogFrame } from '@/components/ui/DialogFrame';

export const inputClass =
  'w-full min-w-0 px-3 py-2 text-sm rounded-[8px] border border-border-strong bg-bg-elevated text-text-primary focus:outline-none focus:ring-2 focus:ring-accent/40 disabled:opacity-50';
export const buttonClass =
  'inline-flex min-h-8 items-center justify-center gap-1.5 px-3 py-1.5 text-sm rounded-[8px] border border-border bg-bg-elevated text-text-secondary hover:bg-bg-hover hover:text-text-primary transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-accent';
export const primaryClass = 'mp-btn mp-btn-primary aggregator-primary';

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex flex-col gap-1.5 min-w-0 text-xs font-medium text-text-secondary">
      {label}
      {children}
    </label>
  );
}
export function AggregatorDialog({
  title,
  children,
  footer,
  onClose,
  busy = false,
  closeOnBackdrop = true,
  onBackdropBlocked,
  width = 620,
}: {
  title: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  onClose: () => void;
  busy?: boolean;
  closeOnBackdrop?: boolean;
  onBackdropBlocked?: () => void;
  width?: number;
}) {
  const { t } = useTranslation();
  return (
    <DialogFrame
      open
      onClose={onClose}
      busy={busy}
      closeOnBackdrop={closeOnBackdrop}
      onBackdropBlocked={onBackdropBlocked}
      width={width}
      title={title}
      closeLabel={t('common.close')}
      surfaceClassName="aggregator-surface"
      bodyClassName="space-y-4"
      footer={footer}
    >
      {children}
    </DialogFrame>
  );
}

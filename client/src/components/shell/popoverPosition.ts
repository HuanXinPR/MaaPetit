import type { CSSProperties } from 'react';

export interface AnchoredPopoverOptions {
  panelWidth?: number;
  estimatedHeight?: number;
  gap?: number;
  margin?: number;
}

/**
 * Computes viewport-clamped fixed positioning for anchored popovers regardless of whether
 * the trigger lives in the left sidebar, top bar, or bottom status bar.
 */
export function computeAnchoredPopoverStyle(
  rect: DOMRect,
  options: AnchoredPopoverOptions = {},
): CSSProperties {
  const {
    panelWidth = 320,
    estimatedHeight = 360,
    gap = 8,
    margin = 12,
  } = options;

  const vw = typeof window !== 'undefined' ? window.innerWidth : 1280;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 800;
  const effectiveWidth = Math.min(panelWidth, vw - margin * 2);

  const style: CSSProperties = {};

  // Horizontal placement: bottom-bar anchors align flush with anchor left edge so status text length never shifts the popover;
  // left sidebar anchors open to the right of sidebar; right-side anchors align right.
  const isLeftAnchor = rect.left + rect.width / 2 < vw / 2;
  const isBottomAnchor = rect.top > vh / 2;
  if (isLeftAnchor) {
    const preferRightOfTrigger = !isBottomAnchor && rect.right + gap + effectiveWidth <= vw - margin;
    const rawLeft = preferRightOfTrigger ? rect.right + gap : rect.left;
    style.left = Math.max(margin, Math.min(rawLeft, vw - effectiveWidth - margin));
  } else {
    const rawRight = vw - rect.right;
    style.right = Math.max(margin, Math.min(rawRight, vw - effectiveWidth - margin));
  }

  // Vertical placement: open downward when room allows, otherwise flip above the anchor.
  const roomBelow = vh - rect.bottom - gap - margin;
  const roomAbove = rect.top - gap - margin;
  if (roomBelow >= estimatedHeight || roomBelow >= roomAbove) {
    const rawTop = rect.bottom + gap;
    style.top = Math.max(margin, Math.min(rawTop, vh - Math.min(estimatedHeight, vh - margin * 2) - margin));
  } else {
    const rawBottom = vh - rect.top + gap;
    style.bottom = Math.max(margin, Math.min(rawBottom, vh - margin * 2));
  }

  return style;
}

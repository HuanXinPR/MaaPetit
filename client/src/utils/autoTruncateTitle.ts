const TRUNCATE_SELECTOR = '.truncate, .text-ellipsis, [class*="line-clamp-"]';

/**
 * Syncs native `title` tooltip on a truncated element based on actual visual overflow.
 * Preserves author-supplied `title` attributes and clears previously auto-applied titles
 * when the container widens enough to fit the full text.
 */
export function syncAutoTruncateTitle(el: HTMLElement): void {
  const isAutoManaged = el.dataset.mpAutoTitle === '1';
  if (el.hasAttribute('title') && !isAutoManaged) {
    return;
  }

  const isOverflowing =
    el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1;

  if (isOverflowing) {
    const text = (el.textContent || '').replace(/\s+/g, ' ').trim();
    if (text) {
      el.setAttribute('title', text);
      el.dataset.mpAutoTitle = '1';
      return;
    }
  }

  if (isAutoManaged) {
    el.removeAttribute('title');
    delete el.dataset.mpAutoTitle;
  }
}

let installed = false;

/**
 * Installs a single lightweight document-level mouseover listener that shows native
 * tooltips for any `.truncate` / `.line-clamp-*` text only when it is visually clipped.
 */
export function installAutoTruncateTitle(): () => void {
  if (installed || typeof document === 'undefined') {
    return () => {};
  }
  installed = true;

  const handleMouseOver = (event: MouseEvent) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const candidate = target.closest<HTMLElement>(TRUNCATE_SELECTOR);
    if (!candidate) return;
    syncAutoTruncateTitle(candidate);
  };

  document.addEventListener('mouseover', handleMouseOver, { passive: true });

  return () => {
    document.removeEventListener('mouseover', handleMouseOver);
    installed = false;
  };
}

/// <reference types="vite/client" />

declare const __MXU_VERSION__: string;

declare module 'driver.js' {
  export interface Driver {
    drive: () => void;
    destroy: () => void;
    isActive: () => boolean;
    moveNext: () => void;
    movePrevious: () => void;
  }

  export interface PopoverDOM {
    wrapper: HTMLElement;
    arrow: HTMLElement;
    title: HTMLElement;
    description: HTMLElement;
    footer: HTMLElement;
    footerButtons: HTMLElement;
    previousButton: HTMLButtonElement;
    nextButton: HTMLButtonElement;
    closeButton: HTMLButtonElement;
  }

  export interface DriverStep {
    element: string;
    popover: {
      title: string;
      description: string;
      side: 'left' | 'right' | 'top' | 'bottom';
      align: 'start' | 'center' | 'end';
      showButtons: Array<'next' | 'previous' | 'close'>;
      prevBtnText?: string;
      nextBtnText?: string;
      doneBtnText?: string;
      onPrevClick?: (
        _el: unknown,
        _step: unknown,
        context: {
          driver: Driver;
        },
      ) => void;
      onNextClick?: (
        _el: unknown,
        _step: unknown,
        context: {
          driver: Driver;
        },
      ) => void;
    };
  }

  export interface DriverConfig {
    steps: DriverStep[];
    animate: boolean;
    showProgress?: boolean;
    progressText?: string;
    overlayColor: string;
    overlayOpacity: number;
    stagePadding: number;
    stageRadius: number;
    allowClose: boolean;
    popoverClass: string;
    onPopoverRender?: (popover: PopoverDOM) => void;
    onDestroyed: () => void;
  }

  export function driver(options: DriverConfig): Driver;
}

declare module 'driver.js/dist/driver.css';

import { useEffect, useRef, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { useOptionalShell } from '@/components/shell/ShellContext';
import { loggers } from '@/utils/logger';
import type {
  Driver as DriverInstance,
  DriverConfig as DriverFactoryOptions,
  DriverStep as DriveStep,
} from 'driver.js';

type DriverFactory = (options: DriverFactoryOptions) => DriverInstance;

let driverFactoryPromise: Promise<DriverFactory> | null = null;
const log = loggers.app;

async function loadDriverFactory(): Promise<DriverFactory> {
  if (!driverFactoryPromise) {
    driverFactoryPromise = (async () => {
      try {
        await import('driver.js/dist/driver.css');
        const module = await import('driver.js');
        return module.driver;
      } catch (error) {
        // 动态导入临时失败时允许后续重试
        driverFactoryPromise = null;
        throw error;
      }
    })();
  }
  return driverFactoryPromise;
}

/**
 * 检查当前是否有任何模态弹窗（z-50 级别的 fixed 遮罩）正在显示。
 * 涵盖 WelcomeDialog、InstallConfirmModal、VCRedistModal、
 * BadPathModal、VersionWarningModal 等所有全局遮罩。
 */
function hasActiveModal(): boolean {
  // 优先识别显式阻塞标记，同时兼容旧版 fixed z-50 / z-[130] / z-[150] 遮罩
  const overlays = document.querySelectorAll(
    '[data-mp-blocking-modal="true"], .fixed.inset-0.z-50, .fixed.inset-x-0.z-50, .fixed.inset-0.z-\\[130\\], .fixed.inset-x-0.z-\\[130\\], .fixed.inset-0.z-\\[150\\], .fixed.inset-x-0.z-\\[150\\]',
  );
  return overlays.length > 0;
}

function waitForElementVisible(selector: string, timeoutMs = 600): Promise<boolean> {
  return new Promise((resolve) => {
    const start = performance.now();
    const check = () => {
      const el = document.querySelector<HTMLElement>(selector);
      const clipAncestor = el?.closest<HTMLElement>('[data-add-task-clip="true"]');
      const visibleHeight = clipAncestor
        ? clipAncestor.getBoundingClientRect().height
        : (el?.getBoundingClientRect().height ?? 0);
      if (el && el.getBoundingClientRect().height > 16 && visibleHeight > 16) {
        resolve(true);
        return;
      }
      if (performance.now() - start >= timeoutMs) {
        resolve(false);
        return;
      }
      window.setTimeout(check, 50);
    };
    check();
  });
}

/**
 * 新用户引导覆盖层
 * 使用 driver.js 高亮连接设置面板，引导用户完成首次配置。
 * 会等待所有模态弹窗（Welcome、安装确认等）关闭后再显示。
 */
export function OnboardingOverlay() {
  const { t } = useTranslation();
  const shell = useOptionalShell();
  const isDesktopShell = Boolean(shell);
  const {
    onboardingCompleted,
    setOnboardingCompleted,
    setShowAddTaskPanel,
    currentPage,
  } = useAppStore(
    useShallow((state) => ({
      onboardingCompleted: state.onboardingCompleted,
      setOnboardingCompleted: state.setOnboardingCompleted,
      setShowAddTaskPanel: state.setShowAddTaskPanel,
      currentPage: state.currentPage,
    })),
  );

  const driverRef = useRef<DriverInstance | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const startedRef = useRef(false);
  // 仅合法完成路径置 true；组件卸载触发的 destroy 走 false 分支，下次重新弹出
  const tourFinishedRef = useRef(false);

  // 启动 driver.js 引导（仅在主页执行）
  const startTour = useCallback(async () => {
    if (startedRef.current || onboardingCompleted || currentPage !== 'main') return;

    const connectAnchor =
      isDesktopShell && document.getElementById('desktop-connect-trigger')
        ? '#desktop-connect-trigger'
        : '#connection-panel';
    if (!document.querySelector(connectAnchor)) return;

    startedRef.current = true;
    const initialAddTaskOpen = isDesktopShell
      ? Boolean(shell?.showAddTaskPanel)
      : useAppStore.getState().showAddTaskPanel;
    const setAddTaskVisible = (visible: boolean) => {
      if (isDesktopShell && shell) {
        shell.setShowAddTaskPanel(visible);
      } else {
        setShowAddTaskPanel(visible);
      }
    };

    const hasStartStopButton = Boolean(document.querySelector('[data-role="start-stop-button"]'));

    const steps: DriveStep[] = isDesktopShell
      ? [
          {
            element: connectAnchor,
            popover: {
              title: t('onboarding.title', '连接游戏窗口'),
              description: t('onboarding.desktopMessage'),
              side: 'top',
              align: 'start',
              showButtons: ['next'],
              nextBtnText: t('onboarding.next'),
            },
          },
          ...(document.querySelector('#sidebar-autoflow-entry')
            ? [
                {
                  element: '#sidebar-autoflow-entry',
                  popover: {
                    title: t('onboarding.sidebarTitle', '自动流入口'),
                    description: t(
                      'onboarding.sidebarMessage',
                      '左侧边栏顶部为「自动流」主工作台，下方分组收纳规划、图鉴、聚合站、常驻辅助与统计等独立页面。',
                    ),
                    side: 'right' as const,
                    align: 'start' as const,
                    showButtons: ['previous', 'next'] as ('previous' | 'next')[],
                    prevBtnText: t('onboarding.prev'),
                    nextBtnText: t('onboarding.next'),
                  },
                },
              ]
            : []),
          {
            element: '#tab-bar-area',
            popover: {
              title: t('onboarding.tabBarTitle'),
              description: t('onboarding.desktopTabBarMessage'),
              side: 'bottom',
              align: 'start',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              nextBtnText: t('onboarding.next'),
            },
          },
          {
            element: '#task-queue-area',
            popover: {
              title: t('onboarding.taskListTitle'),
              description: t('onboarding.taskListMessage'),
              side: 'right',
              align: 'start',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              nextBtnText: t('onboarding.next'),
              onNextClick: (_el, _step, { driver: d }) => {
                setAddTaskVisible(true);
                void waitForElementVisible('#add-task-panel').then((visible) => {
                  if (visible) d.moveNext();
                });
              },
            },
          },
          {
            element: '#add-task-panel',
            popover: {
              title: t('onboarding.addTaskTitle'),
              description: t('onboarding.desktopAddTaskMessage'),
              side: 'left',
              align: 'start',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              nextBtnText: t('onboarding.next'),
              doneBtnText: t('onboarding.gotIt'),
              onPrevClick: (_el, _step, { driver: d }) => {
                setAddTaskVisible(initialAddTaskOpen);
                d.movePrevious();
              },
              onNextClick: (_el, _step, { driver: d }) => {
                setAddTaskVisible(initialAddTaskOpen);
                if (!hasStartStopButton) {
                  tourFinishedRef.current = true;
                }
                d.moveNext();
              },
            },
          },
          ...(hasStartStopButton
            ? [
                {
                  element: '[data-role="start-stop-button"]',
                  popover: {
                    title: t('onboarding.startTitle', '开始运行任务'),
                    description: t(
                      'onboarding.startMessage',
                      '配置好任务与定时策略后，点击右上角「开始任务」即可按队列顺序自动执行；运行期间底部日志抽屉会自动展开。',
                    ),
                    side: 'bottom' as const,
                    align: 'end' as const,
                    showButtons: ['previous', 'next'] as ('previous' | 'next')[],
                    prevBtnText: t('onboarding.prev'),
                    doneBtnText: t('onboarding.gotIt'),
                    onPrevClick: (_el: unknown, _step: unknown, { driver: d }: { driver: DriverInstance }) => {
                      setAddTaskVisible(true);
                      void waitForElementVisible('#add-task-panel').then((visible) => {
                        if (visible) d.movePrevious();
                      });
                    },
                    onNextClick: (_el: unknown, _step: unknown, { driver: d }: { driver: DriverInstance }) => {
                      tourFinishedRef.current = true;
                      d.moveNext();
                    },
                  },
                },
              ]
            : []),
        ]
      : [
          {
            element: connectAnchor,
            popover: {
              title: t('onboarding.title'),
              description: t('onboarding.message'),
              side: 'left',
              align: 'start',
              showButtons: ['next'],
              nextBtnText: t('onboarding.next'),
            },
          },
          {
            element: '#tab-bar-area',
            popover: {
              title: t('onboarding.tabBarTitle'),
              description: t('onboarding.tabBarMessage'),
              side: 'bottom',
              align: 'start',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              nextBtnText: t('onboarding.next'),
            },
          },
          {
            element: '#task-queue-area',
            popover: {
              title: t('onboarding.taskListTitle'),
              description: t('onboarding.taskListMessage'),
              side: 'top',
              align: 'center',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              nextBtnText: t('onboarding.next'),
              onNextClick: (_el, _step, { driver: d }) => {
                setAddTaskVisible(true);
                void waitForElementVisible('#add-task-panel').then((visible) => {
                  if (visible) d.moveNext();
                });
              },
            },
          },
          {
            element: '#add-task-panel',
            popover: {
              title: t('onboarding.addTaskTitle'),
              description: t('onboarding.addTaskMessage'),
              side: 'top',
              align: 'center',
              showButtons: ['previous', 'next'],
              prevBtnText: t('onboarding.prev'),
              doneBtnText: t('onboarding.gotIt'),
              onPrevClick: (_el, _step, { driver: d }) => {
                setAddTaskVisible(initialAddTaskOpen);
                d.movePrevious();
              },
              onNextClick: (_el, _step, { driver: d }) => {
                tourFinishedRef.current = true;
                d.moveNext();
              },
            },
          },
        ];

    try {
      const createDriver = await loadDriverFactory();
      // 异步加载完成后复核用户仍停留在主页且未出现新模态框
      if (
        useAppStore.getState().currentPage !== 'main' ||
        useAppStore.getState().onboardingCompleted ||
        hasActiveModal()
      ) {
        startedRef.current = false;
        return;
      }
      const driverInstance = createDriver({
        steps,
        animate: true,
        showProgress: true,
        progressText: '{{current}} / {{total}}',
        overlayColor: 'rgb(15, 23, 42)',
        overlayOpacity: 0.42,
        stagePadding: 6,
        stageRadius: 10,
        allowClose: false,
        popoverClass: 'mxu-onboarding-popover',
        onPopoverRender: (popover) => {
          const footer = popover.footerButtons;
          if (!footer || footer.querySelector('.mxu-onboarding-skip')) return;
          const btn = document.createElement('button');
          // className 不能包含 "driver-popover"，否则会被 driver.js 的事件嗅探吞掉点击
          btn.className = 'mxu-onboarding-skip';
          btn.type = 'button';
          btn.textContent = t('onboarding.skip', '跳过引导');
          btn.addEventListener('click', () => {
            tourFinishedRef.current = true;
            setAddTaskVisible(initialAddTaskOpen);
            driverRef.current?.destroy();
          });
          footer.insertBefore(btn, footer.firstChild);
        },
        onDestroyed: () => {
          setAddTaskVisible(initialAddTaskOpen);
          // 唯一的 completed 写入口；中途关闭（含关软件）走 false 分支，下次重新弹
          if (tourFinishedRef.current) {
            setOnboardingCompleted(true);
          } else {
            startedRef.current = false;
          }
          // driver.js 会在 onDestroyed 返回后同步把焦点还原到 __activeOnDestroyed，
          // 延后一个微任务清除，避免引导结束后搜索框或其他控件意外获得焦点
          queueMicrotask(() => {
            if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
              document.activeElement.blur();
            }
          });
        },
      });

      driverRef.current = driverInstance;
      driverInstance.drive();
    } catch (err) {
      startedRef.current = false;
      log.warn('Failed to load onboarding driver:', err);
    }
  }, [onboardingCompleted, currentPage, t, setOnboardingCompleted, setShowAddTaskPanel, isDesktopShell]);

  // 等待所有模态弹窗关闭且位于主页后再启动引导
  useEffect(() => {
    if (onboardingCompleted || startedRef.current || currentPage !== 'main') return;

    let cancelled = false;
    let postModalDelay: ReturnType<typeof setTimeout> | null = null;

    // 先等一个初始延迟，让界面和可能的模态弹窗都渲染完成
    const initialDelay = setTimeout(() => {
      if (cancelled) return;
      // 如果此时没有模态弹窗，直接启动
      if (!hasActiveModal()) {
        void startTour();
        return;
      }

      // 否则轮询等待模态弹窗关闭
      pollTimerRef.current = setInterval(() => {
        if (cancelled) return;
        if (!hasActiveModal()) {
          if (pollTimerRef.current) {
            clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
          // 模态弹窗关闭后再延迟一小段时间，让退出动画完成
          postModalDelay = setTimeout(() => {
            if (!cancelled && useAppStore.getState().currentPage === 'main') {
              void startTour();
            }
          }, 300);
        }
      }, 200);
    }, 600);

    return () => {
      cancelled = true;
      clearTimeout(initialDelay);
      if (postModalDelay) {
        clearTimeout(postModalDelay);
        postModalDelay = null;
      }
      if (pollTimerRef.current) {
        clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
      if (driverRef.current?.isActive()) {
        driverRef.current.destroy();
      }
    };
  }, [onboardingCompleted, currentPage, startTour]);

  // driver.js 自己管理 DOM，这个组件不需要渲染任何内容
  return null;
}

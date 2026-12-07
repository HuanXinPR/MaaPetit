# Connection, Display & HDR

Reliable recognition and input depend on clean frame capture, matching aspect-ratio scaling, and matching Windows privilege levels. Check the settings on this page whenever captures appear black, washed out, or unresponsive to clicks.

## Window Binding & Permissions

The **Connection Settings** panel in the right column defaults to the **Petit Planet PC (Windows)** controller and **Default Resource (Simplified Chinese)**. When you start a task queue or toggle **Resident Assist**, MaaPetit automatically locates the active game window (`UnityWndClass` or `UnrealWindow` titled `Petit Planet` or `星布谷地`), attaches to it, and scales captured frames to a `720`-pixel short side.

Keep two Windows rules in mind during any run:

- **Never minimize the game window**: Minimizing *Petit Planet* to the taskbar stops Windows from rendering new frames, causing frozen or black captures. In **Background Mode**, other normal windows can sit in front of the game, as long as the game window itself stays unminimized on the current virtual desktop.
- **Match Administrator privileges**: When the game client runs elevated (as Administrator), a standard-privilege `MaaPetit.exe` can still capture frames, but Windows User Interface Privilege Isolation (UIPI) silently drops simulated clicks and keystrokes. Right-click `MaaPetit.exe` and choose **Run as administrator** to restore input control.

## Game Display Profiles (16:9 & 16:10)

Set **Settings -> Task Settings -> Runtime Behavior -> Game Display Profile** to match your current in-game aspect ratio:

| Profile | Target Resolutions | Notes |
| --- | --- | --- |
| `16:9 Windowed (default)` | `1920x1080`, `1600x900`, `1280x720`, and other 16:9 windowed or borderless modes | Baseline profile for all UI templates and coastal camera geometry |
| `16:10 Fullscreen` | `2560x1600`, `1920x1200`, and other 16:10 displays (native fullscreen or top/bottom letterboxed) | Adjusts HUD offsets and crops letterbox bars automatically |

Queued tasks apply display profile changes on their next run. If **Resident Assist** is active when you switch profiles, it restarts automatically with the updated coordinate mapping.

## Windows HDR Capture Compatibility

On monitors with Windows HDR enabled, standard SDR screen capture clips bright highlights and washes out colors. That color shift can hide golden-rim fish shadows on sunlit water, distort red fishing-line tension cues, or cause ingredient slot quality checks to abort.

The MaaPetit desktop client includes a native Windows Graphics Capture (WGC) `FP16` pipeline paired with a D3D11 GPU hue-preserving tone-mapping compute shader. It reads your monitor's Windows SDR reference white level (`203` nits default) and maps high-dynamic-range frames back to accurate SDR colors in real time.

> [!TIP]
> HDR capture compatibility modifies only MaaPetit's internal capture buffer. It never changes Windows display settings or the HDR picture rendered on your monitor.

### HDR Modes & Brightness Compensation

Configure HDR handling under **Settings -> General -> HDR Capture Compatibility (Windows)** (desktop client only):

| Setting | Options / Range | Behavior |
| --- | --- | --- |
| **Capture Mode** | `Auto Detect (Recommended)` (`auto`, default) | Checks whether the game's monitor has Windows HDR active on connect; enables WGC FP16 tone mapping on HDR displays and keeps standard capture on SDR displays |
| **Capture Mode** | `Force HDR FP16 Capture` (`force`) | Always uses the WGC FP16 + GPU tone-mapping controller regardless of reported OS HDR state; useful on multi-monitor setups where Windows reports mixed HDR states |
| **Capture Mode** | `Off (Keep SDR)` (`off`) | Disables the custom HDR controller and falls back to standard Win32 capture (`FramePool` / `DXGI` / `ScreenDC` / `PrintWindow`) |
| **HDR Brightness Compensation** | `50%` to `150%` (step `5%`, default `100%`) | Scales tone-mapped exposure relative to your Windows SDR white level; click **Reset** to return to `100%` |

### Hot-Apply vs. Reconnect Rules

- **Applied immediately (no reconnect needed)**: Dragging the **HDR Brightness Compensation** slider, or switching between `Auto Detect (Recommended)` and `Force HDR FP16 Capture`, updates the live GPU shader immediately.
- **Reconnect required**: Switching to or from `Off (Keep SDR)` changes the underlying MaaFramework controller instance. Reconnect the game window in **Connection Settings** (or stop and restart your task) for the change to take effect.

If fish shadows or UI badges still look over-bright or dim with HDR active, nudge **HDR Brightness Compensation** in `5%` steps between `85%` and `115%`. Also disable GPU driver overlays such as NVIDIA Game Filter or Windows Auto HDR forced post-processing if colors remain distorted.

## Focus-Lost Behavior

Control what happens when you click into another window while tasks are running under **Settings -> Task Settings -> Runtime Behavior -> When Game Loses Focus**:

| Mode | Runtime Behavior | Supported Tasks |
| --- | --- | --- |
| `Auto-Pause` (default) | Pauses task input and launch timeout timers as soon as the game loses focus; resumes automatically when you return to the game window | All tasks (recommended for everyday use) |
| `Refocus Game` | Periodically brings the *Petit Planet* window back to the foreground every few seconds to keep running | All tasks (useful for unattended runs where background popups steal focus) |
| `Background Mode (briefly borrows cursor on click)` | Leaves the game unfocused; locks and borrows the mouse cursor for a split second during UI clicks, then restores the cursor position immediately | UI-only claim tasks (Mailbox, Event Center, Loomi Footprints, Encyclopedia) |

> [!WARNING]
> Tasks that require continuous foreground camera movement or character steering (3D Auto-Navigation, Galactic Bazaar Daily Social when departing from your home planet, and all Auto-Fishing modes) are marked **Foreground only** and skipped automatically while `Background Mode` is selected. Switch back to `Auto-Pause` or `Refocus Game` before running them.

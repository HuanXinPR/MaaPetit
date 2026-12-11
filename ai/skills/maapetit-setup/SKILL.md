---
name: maapetit-setup
description: Configure MaaPetit and control Petit Planet (星布谷地) character movement, camera, M-map, and A* navigation via MCP.
---

# MaaPetit Setup & Live Game Control Guide

1. **Default-Enabled Endpoints**:
   - **Streamable HTTP MCP** (auto-started whenever `MaaPetit.exe` is running): `http://127.0.0.1:12701/mcp`
   - **Stdio MCP** (works both while `MaaPetit.exe` is running and standalone): `<MaaPetit>\python\python.exe -m maapetit.mcp` (write & live game control enabled by default; pass `--read-only` to disable).
2. **Prerequisites**:
   - Run **Petit Planet (星布谷地)** on Windows in a 16:9 resolution (e.g., `1920x1080` or `1280x720`).
   - Run MaaPetit (or external MCP host) as Administrator so the Win32 `Seize` controller and `FramePool` screencap can interact with the game window.
3. **Available Tool Groups**:
   - **Setup & Live Config Sync**: `get_setup_status`, `list_tasks`, `get_task_options`, `read_manual`, `set_task_enabled`, `add_task`, `set_task_option`, `set_game_keys`.
   - **Live Screen & Character Motion**: `get_game_state`, `capture_game_screen` (with optional PaddleOCR & JPEG image block), `move_character` (8-way `WASD`, `duration_ms` or `distance_m`, `sprint`, `jump`), `turn_camera` (`yaw_delta_deg` / `dx` / `dy` / `pitch_top_down`), `press_game_key`, `click_or_swipe_game`.
   - **M-Map & Island Navigation**: `open_map`, `close_map`, `move_map` (`north/south/east/west` WASD pan, drag, `in/out/max/min` zoom, boundary stall detection), `locate_player_on_map` (closed-loop arrow tracking + max-zoom damped centering + panorama/grid coordinate projection), `navigate_to_map_point` (2.5D A* pathfinding).

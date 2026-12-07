# Safe Auto-Cooking

**Safe Auto-Cooking** batch-cooks a selected dish at any stove while ensuring your purple (*Superior*) and gold (*Supreme*) ingredients are never consumed by accident.

## Starting a Batch Run

1. Open **Add Task -> Fishing & Cooking** and add **Safe Auto-Cooking** to your current tab.
2. Expand the task options if you want to cap **Max Cooking Rounds**:
   - `Unlimited (stop when out of normal mats or purple/gold appears)` (default)
   - Fixed batch limits: `5 rounds`, `10 rounds`, `20 rounds`, or `50 rounds`
3. Inside *Petit Planet*, interact with a stove to open the cooking screen and click the recipe you want to make.
4. Check **Safe Auto-Cooking** in MaaPetit and click **Start Tasks** (default hotkey `F10`).

## Continuous Cooking Flow

- **Leaves the quantity slider untouched**: MaaPetit cooks one round at a time without dragging the bottom quantity bar, so it cleanly finishes leftover stacks even when fewer than 5 portions of normal ingredients remain.
- **Fast cutscene & settlement skipping**: After each round starts, the agent skips the cooking animation, clears the dish and mastery summary screen, closes the *Item Obtained* popup, and returns to the recipe screen for the next round.

## Two-Layer Purple & Gold Protection

Game stoves automatically fill ingredient slots with higher-rarity items once normal stacks run dry. Safe Auto-Cooking blocks that fallback with two independent checks on every round:

1. **Two-Frame Slot Quality Verification**: Before clicking *Start Cooking*, MaaPetit samples the quality background color of every active ingredient slot on the right across two consecutive frames. Every slot must confirm as normal quality; if any slot displays purple (*Superior*), gold (*Supreme*), or an ambiguous/unreadable background, the task halts immediately without starting the stove.
2. **High-Quality Confirmation Prompt Cancel**: If an individual slot contains a mixed stack or triggers the in-game warning popup asking *"This cooking session will use high-quality ingredients. Confirm?"*, MaaPetit immediately clicks **Cancel** and stops the task safely.

> [!TIP]
> Looking for high-stamina dishes that require zero rare ingredients for AFK fishing? Open **Cooking Recipe Workbench -> Pantry Matcher**, pick the **Fishing Loop** preset, and keep **Ingredient Quality** set to `Normal Only (No Purple/Gold)`.

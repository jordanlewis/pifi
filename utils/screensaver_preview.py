#!/usr/bin/env python3

import argparse
import os
import random
import sys
import time
import traceback

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Build registry dynamically from ScreensaverManager
from pifi.config import Config
from pifi.led.frameplayerbase import FramePlayerBase
from pifi.logger import Logger
from pifi.screensaver.screensavermanager import ScreensaverManager
from pifi.screensaver.transitionplayer import TransitionPlayer

SCREENSAVER_REGISTRY = []
for screensaver_id, cls in ScreensaverManager.SCREENSAVER_CLASSES.items():
    module_path = cls.__module__
    class_name = cls.__name__
    name = cls.get_id()
    description = cls.get_description()
    config_key = cls.get_id()

    SCREENSAVER_REGISTRY.append((name, module_path, class_name, description, config_key))

SCREENSAVER_REGISTRY.sort(key=lambda x: x[0])

# Build lookup dicts
SCREENSAVER_BY_NAME = {s[0]: s for s in SCREENSAVER_REGISTRY}
# Also allow aliases without underscores
for s in SCREENSAVER_REGISTRY:
    alias = s[0].replace('_', '')
    if alias != s[0]:
        SCREENSAVER_BY_NAME[alias] = s


class TerminalFramePlayer(FramePlayerBase):
    """
    Mock LedFramePlayer that renders frames to the terminal using ANSI colors.

    Uses the upper-half block character (▀) to render 2 vertical pixels per
    character cell - foreground color for top pixel, background for bottom.
    """

    # Upper half block - foreground is top pixel, background is bottom
    HALF_BLOCK = '▀'

    def __init__(self, width, height, scale=1):
        self.width = width
        self.height = height
        self.scale = scale
        self._blocks = self.HALF_BLOCK * scale
        self._black_row = b'\x00' * (width * 3)
        self._frame_count = 0
        self._start_time = time.time()
        self._current_frame = None
        self._prev_rendered = None
        self._odd_height = (height % 2) == 1
        self._status_row = (height + 1) // 2 + 1

    def __enter__(self):
        # Hide cursor and clear screen
        self._prev_rendered = None
        sys.stdout.write('\033[?25l')  # Hide cursor
        sys.stdout.write('\033[2J')     # Clear screen
        sys.stdout.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore terminal state
        sys.stdout.write('\033[0m')     # Reset colors
        sys.stdout.write('\033[?25h')   # Show cursor
        sys.stdout.write('\n')
        sys.stdout.flush()
        return False  # don't suppress exceptions

    def play_frame(self, frame):
        """Render a frame to the terminal."""
        self._current_frame = frame.copy()
        self._render_frame(frame)
        self._frame_count += 1

    def get_current_frame(self):
        """Return the last rendered frame (needed by TransitionPlayer)."""
        if self._current_frame is None:
            return None
        return self._current_frame.copy()

    def fade_to_frame(self, frame):
        """For terminal preview, just render directly (no fade)."""
        self.play_frame(frame)

    def clear_screen(self):
        """Clear the terminal."""
        self._prev_rendered = None
        sys.stdout.write('\033[2J')
        sys.stdout.flush()

    def _render_frame(self, frame):
        """Render frame using ANSI 24-bit color codes with diff-skipping and color elision."""
        h = self.height
        w = self.width
        scale = self.scale
        blocks = self._blocks
        frame_u8 = np.ascontiguousarray(frame, dtype=np.uint8)
        prev = self._prev_rendered

        # Compute per-cell dirty mask (each terminal row covers 2 pixel rows)
        dirty = None
        if prev is not None and prev.shape == frame_u8.shape:
            diff = np.any(frame_u8 != prev, axis=2)
            if self._odd_height:
                dirty = np.empty(((h + 1) // 2, w), dtype=bool)
                dirty[:-1] = diff[0:h - 1:2] | diff[1:h:2]
                dirty[-1] = diff[-1]
            else:
                dirty = diff[0::2] | diff[1::2]
            # If almost everything changed, a contiguous full redraw emits fewer cursor moves
            if int(dirty.sum()) > (dirty.size * 3) // 4:
                dirty = None

        raw = frame_u8.tobytes()
        row_bytes = w * 3
        black_row = self._black_row
        out = []
        append = out.append

        if dirty is None:
            append('\033[H')
            for y in range(0, h, 2):
                t_off = y * row_bytes
                top = raw[t_off:t_off + row_bytes]
                if y + 1 < h:
                    b_off = t_off + row_bytes
                    bot = raw[b_off:b_off + row_bytes]
                else:
                    bot = black_row
                prev_fg = None
                prev_bg = None
                for off in range(0, row_bytes, 3):
                    r1 = top[off]; g1 = top[off + 1]; b1 = top[off + 2]
                    r2 = bot[off]; g2 = bot[off + 1]; b2 = bot[off + 2]
                    fg = (r1 << 16) | (g1 << 8) | b1
                    bg = (r2 << 16) | (g2 << 8) | b2
                    if fg != prev_fg:
                        if bg != prev_bg:
                            append(f'\033[38;2;{r1};{g1};{b1};48;2;{r2};{g2};{b2}m{blocks}')
                            prev_fg = fg
                            prev_bg = bg
                        else:
                            append(f'\033[38;2;{r1};{g1};{b1}m{blocks}')
                            prev_fg = fg
                    elif bg != prev_bg:
                        append(f'\033[48;2;{r2};{g2};{b2}m{blocks}')
                        prev_bg = bg
                    else:
                        append(blocks)
                append('\033[0m\n')
        else:
            prev_fg = None
            prev_bg = None
            num_cell_rows = dirty.shape[0]
            for cy in range(num_cell_rows):
                xs = dirty[cy].nonzero()[0].tolist()
                if not xs:
                    continue
                y = cy * 2
                t_off = y * row_bytes
                top = raw[t_off:t_off + row_bytes]
                if y + 1 < h:
                    b_off = t_off + row_bytes
                    bot = raw[b_off:b_off + row_bytes]
                else:
                    bot = black_row
                term_row = cy + 1
                expected_x = -1
                for x in xs:
                    if x != expected_x:
                        append(f'\033[{term_row};{x * scale + 1}H')
                    expected_x = x + 1
                    off = x * 3
                    r1 = top[off]; g1 = top[off + 1]; b1 = top[off + 2]
                    r2 = bot[off]; g2 = bot[off + 1]; b2 = bot[off + 2]
                    fg = (r1 << 16) | (g1 << 8) | b1
                    bg = (r2 << 16) | (g2 << 8) | b2
                    if fg != prev_fg:
                        if bg != prev_bg:
                            append(f'\033[38;2;{r1};{g1};{b1};48;2;{r2};{g2};{b2}m{blocks}')
                            prev_fg = fg
                            prev_bg = bg
                        else:
                            append(f'\033[38;2;{r1};{g1};{b1}m{blocks}')
                            prev_fg = fg
                    elif bg != prev_bg:
                        append(f'\033[48;2;{r2};{g2};{b2}m{blocks}')
                        prev_bg = bg
                    else:
                        append(blocks)
            append(f'\033[0m\033[{self._status_row};1H')

        self._prev_rendered = frame_u8.copy()

        # Add FPS counter
        elapsed = time.time() - self._start_time
        if elapsed > 0:
            fps = self._frame_count / elapsed
            append(f'\033[0mFrame: {self._frame_count} | FPS: {fps:.1f} | Press Ctrl+C to exit\033[K')

        sys.stdout.write(''.join(out))
        sys.stdout.flush()


def parse_config_value(value):
    """
    Auto-detect and parse config value type.

    Tries to parse as int, float, bool, then falls back to string.
    """
    # Try boolean
    if value.lower() in ('true', 'false'):
        return value.lower() == 'true'

    # Try int
    try:
        return int(value)
    except ValueError:
        pass

    # Try float
    try:
        return float(value)
    except ValueError:
        pass

    # Default to string
    return value


def parse_config_options(config_args):
    """
    Parse config options from command line arguments.

    Args:
        config_args: List of "key=value" strings

    Returns:
        Dict mapping config keys to parsed values
    """
    if not config_args:
        return {}

    config_overrides = {}
    for config_arg in config_args:
        if '=' not in config_arg:
            print(f"Error: Invalid config format '{config_arg}'. Expected KEY=VALUE", file=sys.stderr)
            sys.exit(1)

        key, value = config_arg.split('=', 1)
        config_overrides[key] = parse_config_value(value)

    return config_overrides


def setup_mock_config(width, height, config_overrides=None, log_level='quiet'):
    """Set up a mock configuration for testing."""
    # Load actual config files using existing Config class
    # This reads and merges default_config.json and config.json
    try:
        Config.load_config_if_not_loaded(should_set_log_level=False)
    except Exception:
        print("Error loading config files:", file=sys.stderr)
        print("", file=sys.stderr)
        traceback.print_exc()
        print("", file=sys.stderr)
        print("To use the screensaver preview tool, create a config.json file with:", file=sys.stderr)
        print("", file=sys.stderr)
        print('echo "{}" > config.json', file=sys.stderr)
        print("", file=sys.stderr)
        sys.exit(1)

    # Override LED configuration for terminal preview.
    # Default to quiet logging so stdout logs never overwrite the ANSI frame canvas.
    Config.set('log_level', log_level)
    Logger.set_level(log_level)
    Config.set('leds.driver', 'terminal')
    Config.set('leds.display_width', width)
    Config.set('leds.display_height', height)
    Config.set('leds.brightness', 100)
    Config.set('leds.flip_x', False)
    Config.set('leds.flip_y', False)

    # Apply user-specified config overrides
    if config_overrides:
        for key, value in config_overrides.items():
            Config.set(key, value)
            if key == 'log_level':
                Logger.set_level(value)


def get_screensaver(name, frame_player):
    """Get a screensaver instance by name."""
    name = name.lower().replace('-', '_').replace(' ', '_')

    if name not in ScreensaverManager.SCREENSAVER_CLASSES:
        available = [cls.get_id() for cls in ScreensaverManager.SCREENSAVER_CLASSES.values()]
        raise ValueError(f"Unknown screensaver: {name}\nAvailable: {', '.join(available)}")

    cls = ScreensaverManager.SCREENSAVER_CLASSES[name]
    return cls(led_frame_player=frame_player)


def list_screensavers():
    """Print list of available screensavers."""
    print("Available screensavers:")
    max_name_len = max(len(s[0]) for s in SCREENSAVER_REGISTRY)
    for name, _, _, description, _ in SCREENSAVER_REGISTRY:
        print(f"  {name:<{max_name_len}} - {description}")


def main():
    # Build epilog dynamically
    screensaver_list = "\n".join(
        f"  {name:<18} - {desc}"
        for name, _, _, desc, _ in SCREENSAVER_REGISTRY
    )

    parser = argparse.ArgumentParser(
        description='''Terminal-based screensaver preview tool.

Renders screensavers to the terminal using ANSI 24-bit colors,
allowing you to test and preview without a Raspberry Pi.''',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available screensavers:
{screensaver_list}

Examples:
  %(prog)s cosmic_dream
  %(prog)s boids --width 48 --height 24
  %(prog)s game_of_life --scale 2
  %(prog)s boids cosmic_dream lenia --duration 5 --transition-duration 1.5
  %(prog)s --all --duration 8
  %(prog)s melting_clock --config melting_clock.timezone=America/New_York

Config options use dot notation (e.g., screensaver_name.setting_name).
Config values are auto-detected as int, float, bool, or string.
        """
    )

    parser.add_argument(
        'screensavers',
        nargs='*',
        default=['cosmic_dream'],
        help='Name(s) of screensaver(s) to preview (default: cosmic_dream)'
    )

    parser.add_argument(
        '-W', '--width',
        type=int,
        default=28,
        help='Display width in pixels (default: 28)'
    )

    parser.add_argument(
        '-H', '--height',
        type=int,
        default=18,
        help='Display height in pixels (default: 18)'
    )

    parser.add_argument(
        '-s', '--scale',
        type=int,
        default=1,
        help='Horizontal scale factor (default: 1 for ~square pixels, increase if too narrow)'
    )

    parser.add_argument(
        '-l', '--list',
        action='store_true',
        help='List available screensavers and exit'
    )

    parser.add_argument(
        '-a', '--all',
        action='store_true',
        help='Preview all screensavers in sequence'
    )

    parser.add_argument(
        '-d', '--duration',
        type=float,
        default=None,
        help='How long each screensaver plays in seconds (default: until timeout or Ctrl+C)'
    )

    parser.add_argument(
        '-t', '--transition-duration',
        type=float,
        default=1.0,
        help='Duration of transitions between screensavers in seconds (default: 1.0)'
    )

    parser.add_argument(
        '--no-transitions',
        action='store_true',
        help='Disable transitions between screensavers'
    )

    parser.add_argument(
        '-c', '--config',
        action='append',
        metavar='KEY=VALUE',
        help='Set arbitrary config option using dot notation (can be used multiple times). Example: --config melting_clock.timezone=America/New_York'
    )

    parser.add_argument(
        '--log-level',
        choices=list(Logger.STR_TO_LEVEL.keys()),
        default='quiet',
        help='Logger verbosity during preview (default: quiet so logs do not overwrite the ANSI canvas)'
    )

    args = parser.parse_args()

    if args.list:
        list_screensavers()
        return 0

    # Parse config overrides
    config_overrides = parse_config_options(args.config)

    # Set up mock config
    setup_mock_config(args.width, args.height, config_overrides, log_level=args.log_level)

    # Apply duration as screensaver timeout if set
    if args.duration is not None:
        Config.set('screensavers.timeout', args.duration)

    # Apply transition config
    Config.set('screensavers.transitions.duration', args.transition_duration)

    # Build screensaver list
    if args.all:
        screensaver_names = [s[0] for s in SCREENSAVER_REGISTRY]
    else:
        screensaver_names = args.screensavers

    try:
        with TerminalFramePlayer(args.width, args.height, args.scale) as frame_player:
            if len(screensaver_names) == 1 and not args.all:
                # Single screensaver — simple mode
                screensaver = get_screensaver(screensaver_names[0], frame_player)
                print(f"Starting {screensaver_names[0]} ({args.width}x{args.height})...")
                time.sleep(1)
                screensaver.play()
            else:
                # Multiple screensavers with transitions
                run_sequence(screensaver_names, frame_player, args)
    except KeyboardInterrupt:
        print("\nExited.")
        return 0
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


def run_sequence(screensaver_names, frame_player, args):
    """Run multiple screensavers in sequence with transitions, looping forever."""
    use_transitions = not args.no_transitions
    transition_player = TransitionPlayer(frame_player) if use_transitions else None

    print(f"Playing {len(screensaver_names)} screensavers ({args.width}x{args.height})")
    if use_transitions:
        print(f"Transition duration: {args.transition_duration}s")
    if args.duration:
        print(f"Each screensaver: {args.duration}s")
    time.sleep(1)

    current_name = screensaver_names[0]
    remaining = list(screensaver_names[1:])
    next_screensaver = None

    while True:
        # Reuse a screensaver warmed up by last iteration's live transition
        if next_screensaver is not None:
            screensaver = next_screensaver
            next_screensaver = None
        else:
            screensaver = get_screensaver(current_name, frame_player)

        screensaver.play(auto_teardown=not use_transitions)

        # Pick next: drain the initial list first, then random from the full pool
        if remaining:
            next_name = remaining.pop(0)
        else:
            candidates = [n for n in screensaver_names if n != current_name]
            if not candidates:
                candidates = screensaver_names
            next_name = random.choice(candidates)

        can_live = False
        try:
            if not use_transitions:
                continue

            next_screensaver = get_screensaver(next_name, frame_player)
            can_live = (
                screensaver.supports_live_transition()
                and next_screensaver.supports_live_transition()
            )
            if can_live:
                transition_player.play_transition(  # pyright: ignore[reportOptionalMemberAccess]
                    from_screensaver=screensaver,
                    to_screensaver=next_screensaver,
                )
            else:
                transition_player.play_transition()  # pyright: ignore[reportOptionalMemberAccess]
        finally:
            if use_transitions:
                screensaver.teardown()
                # If warm-up didn't complete, discard so we re-instantiate fresh
                if can_live and next_screensaver and not next_screensaver.live_transition_warmed_up:
                    next_screensaver.teardown()
                    next_screensaver = None
            current_name = next_name


if __name__ == '__main__':
    sys.exit(main())

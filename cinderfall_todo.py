from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    import pygame
except ImportError:
    pygame = None  # Allows headless unit testing / autograding of search functions


# =============================================================================
# Cinderfall: Hex Dominion — Adversarial Search Student Starter (TODO)
# =============================================================================
# Theme & Mechanics:
#   Two rival expeditionists — Solaris (Player 0) and Vesper (Player 1) — race
#   across a collapsing hexagonal volcanic island (37 hexes, axial radius 3).
#   Every time a player leaves a non-shrine tile, the ground degrades:
#       Basalt (Solid, 2) -> Cracked (1) -> Magma (0, impassable)
#   Players score points by harvesting Relics (Amber +1, Ruby +2, Crown +4),
#   occupying Eternal Shrines at game end (+1), or trapping their rival with
#   zero legal moves (+6 Isolation Bonus, ending the game immediately).
#
#   Actions per turn (branching factor <= 7):
#     - STEP_<dir>  : Move 1 hex to an adjacent unoccupied passable hex.
#     - VAULT_<dir> : Leap 2 hexes in a straight hex line over a blocked hex
#                     (Magma, Obsidian Pillar, or Opponent) using 1 Vault charge.
#     - QUAKE       : Seismic pulse (3-turn cooldown) that degrades every
#                     non-shrine passable hex adjacent to the opponent by 1.
# =============================================================================

Axial = Tuple[int, int]
Pixel = Tuple[float, float]

WIDTH = 1140
HEIGHT = 720
FPS = 60

PANEL_X = 748
PANEL_W = WIDTH - PANEL_X
BOARD_CX = 374
BOARD_CY = 394
HEX_SIZE = 46
HEX_RADIUS = 3

SOLARIS = 0
VESPER = 1
MAX_PLIES = 36
START_VAULTS = 2
QUAKE_COOLDOWN = 3
ISOLATION_BONUS = 6
SHRINE_END_BONUS = 1

BASE_DEPTHS: Dict[str, int] = {
    "Minimax": 3,
    "Expectimax": 4,
    "Alpha-Beta": 5,
}

HEX_DIRS: Tuple[Tuple[str, Axial], ...] = (
    ("E", (1, 0)),
    ("NE", (1, -1)),
    ("NW", (0, -1)),
    ("W", (-1, 0)),
    ("SW", (-1, 1)),
    ("SE", (0, 1)),
)
DIR_LOOKUP: Dict[str, Axial] = dict(HEX_DIRS)

ACTION_LABELS: Dict[str, str] = {
    **{f"STEP_{d}": f"Step {d}" for d, _ in HEX_DIRS},
    **{f"VAULT_{d}": f"Vault {d}" for d, _ in HEX_DIRS},
    "QUAKE": "Seismic Quake",
}


def hex_distance(a: Axial, b: Axial) -> int:
    dq = a[0] - b[0]
    dr = a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def axial_to_pixel(coord: Axial) -> Pixel:
    q, r = coord
    x = BOARD_CX + HEX_SIZE * (1.5 * q)
    y = BOARD_CY + HEX_SIZE * (math.sqrt(3.0) * 0.5 * q + math.sqrt(3.0) * r)
    return (x, y)


def hex_corners(center: Pixel, radius: float) -> List[Tuple[float, float]]:
    cx, cy = center
    return [
        (
            cx + radius * math.cos(math.radians(60 * i)),
            cy + radius * math.sin(math.radians(60 * i)),
        )
        for i in range(6)
    ]


@dataclass(frozen=True)
class CinderState:
    """Immutable, bitmask-backed state for fast adversarial tree search."""

    p0_pos: int
    p1_pos: int
    p0_score: int
    p1_score: int
    p0_vaults: int
    p1_vaults: int
    p0_quake_cd: int
    p1_quake_cd: int
    solid_mask: int
    cracked_mask: int
    relic_mask: int
    turn: int
    ply: int

    def pos_of(self, side: int) -> int:
        return self.p0_pos if side == SOLARIS else self.p1_pos

    def score_of(self, side: int) -> int:
        return self.p0_score if side == SOLARIS else self.p1_score

    def vaults_of(self, side: int) -> int:
        return self.p0_vaults if side == SOLARIS else self.p1_vaults

    def quake_cd_of(self, side: int) -> int:
        return self.p0_quake_cd if side == SOLARIS else self.p1_quake_cd


@dataclass
class SearchReport:
    algorithm: str
    action: str
    score: float
    nodes: int
    depth: int
    elapsed_ms: float


class CinderWorld:
    """Rules, hex geometry, transitions, and helper utilities for Cinderfall."""

    START_SOLARIS: Axial = (-3, 0)
    START_VESPER: Axial = (3, 0)

    PILLARS: Tuple[Axial, ...] = (
        (-1, -1),
        (1, 1),
        (-1, 2),
        (1, -2),
    )

    SHRINES: Tuple[Axial, ...] = (
        (0, -2),
        (0, 2),
    )

    INITIAL_CRACKED: Tuple[Axial, ...] = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    )

    # Symmetric relic layout: 1 Crown (+4), 4 Rubies (+2), 8 Ambers (+1) = 20 pts
    RELIC_SPEC: Tuple[Tuple[Axial, int, str], ...] = (
        ((0, 0), 4, "crown"),
        ((0, -2), 2, "ruby"),
        ((0, 2), 2, "ruby"),
        ((-2, 2), 2, "ruby"),
        ((2, -2), 2, "ruby"),
        ((-2, 0), 1, "amber"),
        ((2, 0), 1, "amber"),
        ((-1, 1), 1, "amber"),
        ((1, -1), 1, "amber"),
        ((-2, -1), 1, "amber"),
        ((2, 1), 1, "amber"),
        ((-1, -2), 1, "amber"),
        ((1, 2), 1, "amber"),
    )

    def __init__(self) -> None:
        self.coords: List[Axial] = []
        for q in range(-HEX_RADIUS, HEX_RADIUS + 1):
            for r in range(-HEX_RADIUS, HEX_RADIUS + 1):
                if abs(q + r) <= HEX_RADIUS:
                    self.coords.append((q, r))
        self.num_hexes = len(self.coords)
        self.coord_to_idx: Dict[Axial, int] = {c: i for i, c in enumerate(self.coords)}
        self.centers: List[Pixel] = [axial_to_pixel(c) for c in self.coords]

        self.pillar_mask = 0
        for c in self.PILLARS:
            self.pillar_mask |= 1 << self.coord_to_idx[c]

        self.shrine_mask = 0
        for c in self.SHRINES:
            self.shrine_mask |= 1 << self.coord_to_idx[c]

        # Precompute 1-step and 2-step directional neighbor tables for O(1) lookup
        self.step_table: List[Dict[str, int]] = []
        self.vault_table: List[Dict[str, Tuple[int, int]]] = []
        self.neighbors: List[Tuple[int, ...]] = []
        for idx, (q, r) in enumerate(self.coords):
            s_map: Dict[str, int] = {}
            v_map: Dict[str, Tuple[int, int]] = {}
            nbrs: List[int] = []
            for d_name, (dq, dr) in HEX_DIRS:
                mid = (q + dq, r + dr)
                if mid in self.coord_to_idx:
                    mid_idx = self.coord_to_idx[mid]
                    s_map[d_name] = mid_idx
                    nbrs.append(mid_idx)
                    far = (q + 2 * dq, r + 2 * dr)
                    if far in self.coord_to_idx:
                        v_map[d_name] = (mid_idx, self.coord_to_idx[far])
            self.step_table.append(s_map)
            self.vault_table.append(v_map)
            self.neighbors.append(tuple(nbrs))

        # Precompute hex distances
        self.dist_matrix: List[List[int]] = [
            [hex_distance(a, b) for b in self.coords] for a in self.coords
        ]

        # Relic tables
        self.relic_hexes: List[int] = []
        self.relic_values: List[int] = []
        self.relic_kinds: List[str] = []
        self.hex_to_relic: Dict[int, int] = {}
        for k, (coord, val, kind) in enumerate(self.RELIC_SPEC):
            h_idx = self.coord_to_idx[coord]
            self.relic_hexes.append(h_idx)
            self.relic_values.append(val)
            self.relic_kinds.append(kind)
            self.hex_to_relic[h_idx] = k

    def initial_state(self) -> CinderState:
        solid_mask = 0
        cracked_mask = 0
        cracked_set = set(self.INITIAL_CRACKED)
        pillar_set = set(self.PILLARS)
        for idx, coord in enumerate(self.coords):
            if coord in pillar_set:
                continue
            if coord in cracked_set:
                cracked_mask |= 1 << idx
            else:
                solid_mask |= 1 << idx
        all_relics = (1 << len(self.RELIC_SPEC)) - 1
        return CinderState(
            p0_pos=self.coord_to_idx[self.START_SOLARIS],
            p1_pos=self.coord_to_idx[self.START_VESPER],
            p0_score=0,
            p1_score=0,
            p0_vaults=START_VAULTS,
            p1_vaults=START_VAULTS,
            p0_quake_cd=0,
            p1_quake_cd=0,
            solid_mask=solid_mask,
            cracked_mask=cracked_mask,
            relic_mask=all_relics,
            turn=SOLARIS,
            ply=0,
        )

    def tile_stability(self, state: CinderState, idx: int) -> int:
        bit = 1 << idx
        if state.solid_mask & bit:
            return 2
        if state.cracked_mask & bit:
            return 1
        return 0

    def is_passable(self, state: CinderState, idx: int) -> bool:
        bit = 1 << idx
        return bool((state.solid_mask | state.cracked_mask) & bit)

    def is_pillar(self, idx: int) -> bool:
        return bool(self.pillar_mask & (1 << idx))

    def is_shrine(self, idx: int) -> bool:
        return bool(self.shrine_mask & (1 << idx))

    def movement_actions_for(self, state: CinderState, side: int) -> List[str]:
        actor = state.pos_of(side)
        other = state.pos_of(1 - side)
        vaults = state.vaults_of(side)
        passable = state.solid_mask | state.cracked_mask

        moves: List[str] = []
        s_map = self.step_table[actor]
        v_map = self.vault_table[actor]
        for d_name, _ in HEX_DIRS:
            mid = s_map.get(d_name)
            if mid is None:
                continue
            mid_open = bool(passable & (1 << mid)) and (mid != other)
            if mid_open:
                moves.append(f"STEP_{d_name}")
            elif vaults > 0 and d_name in v_map:
                _, far = v_map[d_name]
                if bool(passable & (1 << far)) and far != other:
                    moves.append(f"VAULT_{d_name}")
        return moves

    def quake_targets(self, state: CinderState, side: int) -> List[int]:
        actor = state.pos_of(side)
        other = state.pos_of(1 - side)
        passable = state.solid_mask | state.cracked_mask
        targets: List[int] = []
        for nbr in self.neighbors[other]:
            if nbr == actor:
                continue
            bit = 1 << nbr
            if (passable & bit) and not (self.shrine_mask & bit):
                targets.append(nbr)
        return targets

    def legal_actions(self, state: CinderState) -> List[str]:
        if state.ply >= MAX_PLIES or state.relic_mask == 0:
            return []
        side = state.turn
        moves = self.movement_actions_for(state, side)
        if not moves:
            # Trapped player has no movement: the game ends here and the opponent
            # receives the Isolation Bonus (+6). The trapped player can still win
            # on points if they lead by more than the bonus.
            return []
        if state.quake_cd_of(side) == 0 and self.quake_targets(state, side):
            moves.append("QUAKE")
        return moves

    def is_terminal(self, state: CinderState) -> bool:
        if state.ply >= MAX_PLIES or state.relic_mask == 0:
            return True
        return len(self.movement_actions_for(state, state.turn)) == 0

    def is_trapped(self, state: CinderState, side: int) -> bool:
        return len(self.movement_actions_for(state, side)) == 0

    def action_destination(self, state: CinderState, action: str) -> Optional[int]:
        actor = state.pos_of(state.turn)
        if action.startswith("STEP_"):
            return self.step_table[actor].get(action[5:])
        if action.startswith("VAULT_"):
            pair = self.vault_table[actor].get(action[6:])
            return pair[1] if pair is not None else None
        return None

    def _degrade_tile(self, solid_mask: int, cracked_mask: int, idx: int) -> Tuple[int, int]:
        bit = 1 << idx
        if self.shrine_mask & bit:
            return solid_mask, cracked_mask
        if solid_mask & bit:
            solid_mask &= ~bit
            cracked_mask |= bit
        elif cracked_mask & bit:
            cracked_mask &= ~bit
        return solid_mask, cracked_mask

    def apply_action(self, state: CinderState, action: str) -> CinderState:
        # Fail loudly on illegal actions (e.g. a bad move produced by a buggy
        # ordered_actions) instead of silently putting a piece on magma.
        if action not in self.legal_actions(state):
            raise ValueError(f"Illegal action {action!r} in this state (ply {state.ply})")
        p0_pos, p1_pos = state.p0_pos, state.p1_pos
        p0_score, p1_score = state.p0_score, state.p1_score
        p0_vaults, p1_vaults = state.p0_vaults, state.p1_vaults
        p0_cd, p1_cd = state.p0_quake_cd, state.p1_quake_cd
        solid_mask, cracked_mask = state.solid_mask, state.cracked_mask
        relic_mask = state.relic_mask
        side = state.turn

        if side == SOLARIS:
            p0_cd = max(0, p0_cd - 1)
        else:
            p1_cd = max(0, p1_cd - 1)

        if action == "QUAKE":
            for nbr in self.quake_targets(state, side):
                solid_mask, cracked_mask = self._degrade_tile(solid_mask, cracked_mask, nbr)
            if side == SOLARIS:
                p0_cd = QUAKE_COOLDOWN
            else:
                p1_cd = QUAKE_COOLDOWN
        else:
            origin = state.pos_of(side)
            dest = self.action_destination(state, action)
            if dest is None:
                raise ValueError(f"Illegal action {action!r} from hex {origin}")
            solid_mask, cracked_mask = self._degrade_tile(solid_mask, cracked_mask, origin)
            is_vault = action.startswith("VAULT_")
            if side == SOLARIS:
                p0_pos = dest
                if is_vault:
                    p0_vaults = max(0, p0_vaults - 1)
            else:
                p1_pos = dest
                if is_vault:
                    p1_vaults = max(0, p1_vaults - 1)

            relic_id = self.hex_to_relic.get(dest)
            if relic_id is not None and (relic_mask & (1 << relic_id)):
                relic_mask &= ~(1 << relic_id)
                val = self.relic_values[relic_id]
                if side == SOLARIS:
                    p0_score += val
                else:
                    p1_score += val

        return CinderState(
            p0_pos=p0_pos,
            p1_pos=p1_pos,
            p0_score=p0_score,
            p1_score=p1_score,
            p0_vaults=p0_vaults,
            p1_vaults=p1_vaults,
            p0_quake_cd=p0_cd,
            p1_quake_cd=p1_cd,
            solid_mask=solid_mask,
            cracked_mask=cracked_mask,
            relic_mask=relic_mask,
            turn=1 - side,
            ply=state.ply + 1,
        )

    def final_scores(self, state: CinderState) -> Tuple[int, int, str]:
        """Return (solaris_final, vesper_final, reason) for a terminal state.

        Note: the trapped check also applies when the game ends by the turn limit.
        At MAX_PLIES (36) it is always Solaris's turn, so only Solaris can receive
        the Isolation penalty at that point.
        """
        s0 = state.p0_score + (SHRINE_END_BONUS if self.is_shrine(state.p0_pos) else 0)
        s1 = state.p1_score + (SHRINE_END_BONUS if self.is_shrine(state.p1_pos) else 0)
        reason = "Turn limit reached"
        if state.relic_mask == 0:
            reason = "All relics claimed"
        elif self.is_trapped(state, state.turn):
            if state.turn == SOLARIS:
                s1 += ISOLATION_BONUS
                reason = f"Solaris trapped (+{ISOLATION_BONUS} Vesper)"
            else:
                s0 += ISOLATION_BONUS
                reason = f"Vesper trapped (+{ISOLATION_BONUS} Solaris)"
        return s0, s1, reason

    def reachable_summary(self, state: CinderState, side: int) -> Tuple[int, float]:
        """BFS flood-fill from `side` (blocked by magma, pillars, and rival).

        Returns:
            (reachable_tile_count, proximity_weighted_relic_value)
        """
        start = state.pos_of(side)
        blocked = state.pos_of(1 - side)
        passable = state.solid_mask | state.cracked_mask
        visited = 1 << start
        queue: deque[Tuple[int, int]] = deque([(start, 0)])
        tiles = 0
        relic_potential = 0.0

        while queue:
            cur, dist = queue.popleft()
            if dist > 0:
                tiles += 1
                rid = self.hex_to_relic.get(cur)
                if rid is not None and (state.relic_mask & (1 << rid)):
                    relic_potential += self.relic_values[rid] / (dist + 0.5)
            for nbr in self.neighbors[cur]:
                bit = 1 << nbr
                if (visited & bit) or nbr == blocked or not (passable & bit):
                    continue
                visited |= bit
                queue.append((nbr, dist + 1))

        return tiles, relic_potential


# =============================================================================
# STUDENT ASSIGNMENT SECTION (TODO)
# Complete the following five functions:
#   1. evaluate_state(...)      - Heuristic evaluation function
#   2. ordered_actions(...)     - Move ordering for Alpha-Beta pruning
#   3. minimax_search(...)      - Depth-limited Minimax search
#   4. alpha_beta_search(...)   - Depth-limited Alpha-Beta pruning
#   5. expectimax_search(...)   - Depth-limited Expectimax search
# =============================================================================

# -----------------------------------------------------------------------------
# Conventions for the three search functions
#   * nodes_evaluated = number of times evaluate_state() is called.
#   * Check world.is_terminal(state) BEFORE using legal_actions(); a terminal
#     state has no legal actions.
#   * If the root state is terminal (no legal actions), return
#     ("", evaluate_state(world, state, perspective), 1).
#   * Ties between equal-valued actions: keep the first one found. Minimax and
#     Alpha-Beta must agree on best_score; their best_action may differ among
#     equally good moves because of move ordering.
# -----------------------------------------------------------------------------

def evaluate_state(world: CinderWorld, state: CinderState, perspective: int) -> float:
    """Evaluate a state from the requested player's point of view.

    Terminal outcomes dominate every heuristic feature.  Non-terminal scores
    are built as the difference between two symmetric side evaluations, so
    swapping the perspective negates the result and the symmetric initial
    position evaluates to zero.
    """
    opponent = 1 - perspective

    # Terminal states must use the engine's exact final-score rules, including
    # shrine and isolation bonuses.  Keep wins/losses far outside heuristic
    # values; the ply term prefers quicker wins and delays unavoidable losses.
    if world.is_terminal(state):
        final0, final1, _ = world.final_scores(state)
        my_final = final0 if perspective == SOLARIS else final1
        their_final = final1 if perspective == SOLARIS else final0
        diff = my_final - their_final
        if diff > 0:
            return 10000.0 + 100.0 * diff - state.ply
        if diff < 0:
            return -10000.0 + 100.0 * diff + state.ply
        return 0.0

    late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

    def side_value(side: int) -> float:
        value = 0.0

        # Material: collected relic points remain the most reliable progress
        # signal, but positional terms still matter before the game ends.
        value += 8.0 * state.score_of(side)

        # Mobility excludes QUAKE, correctly measuring the ability to escape.
        moves = len(world.movement_actions_for(state, side))
        value += 1.15 * moves
        if moves <= 1:
            value -= 8.0
        if moves == 0:
            value -= 10.0

        # Connected territory and distance-weighted reachable relic potential.
        territory, relic_potential = world.reachable_summary(state, side)
        value += 0.12 * territory
        value += 2.8 * relic_potential

        # Stability of the tile currently occupied by this player.
        position = state.pos_of(side)
        value += 0.65 * world.tile_stability(state, position)

        # A shrine is permanently stable and yields +1 at game end.  Its
        # strategic value rises as the turn limit approaches.
        if world.is_shrine(position):
            value += 0.35 + 2.0 * late_game

        # Vaults are scarce tactical resources; quake readiness is useful only
        # when the engine currently exposes at least one legal quake target.
        value += 1.35 * state.vaults_of(side)
        quake_targets = world.quake_targets(state, side)
        quake_ready = state.quake_cd_of(side) == 0 and bool(quake_targets)
        if quake_ready:
            value += 0.9

        # Cracked tiles next to the opponent are potential quake collapses.
        # The threat is more urgent when Quake is already available.
        cracked_targets = sum(
            1 for idx in quake_targets if world.tile_stability(state, idx) == 1
        )
        pressure_weight = 0.9 if quake_ready else 0.3
        value += pressure_weight * min(cracked_targets, 4)

        return value

    return side_value(perspective) - side_value(opponent)


def ordered_actions(world: CinderWorld, state: CinderState, perspective: int) -> List[str]:
    """Order legal actions best-first for the player who is moving now.

    The ordering is intentionally a cheap one-ply tactical estimate.  It does
    not call evaluate_state(), so the search node counter continues to mean
    exactly the number of leaf/cutoff evaluations.
    """
    actions = world.legal_actions(state)
    if len(actions) < 2:
        return actions

    mover = state.turn
    rival = 1 - mover
    rival_moves_before = len(world.movement_actions_for(state, rival))
    mover_moves_before = len(world.movement_actions_for(state, mover))
    late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

    scored_actions: List[Tuple[float, str]] = []
    for action in actions:
        next_state = world.apply_action(state, action)

        # A terminal successor is overwhelmingly preferable when it is a win
        # for the mover, and overwhelmingly undesirable when it is a loss.
        if world.is_terminal(next_state):
            s0, s1, _ = world.final_scores(next_state)
            mover_score = s0 if mover == SOLARIS else s1
            rival_score = s1 if mover == SOLARIS else s0
            outcome = mover_score - rival_score
            if outcome > 0:
                rank = 100000.0 + 100.0 * outcome
            elif outcome < 0:
                rank = -100000.0 + 100.0 * outcome
            else:
                rank = 0.0
            scored_actions.append((rank, action))
            continue

        rank = 0.0

        # Immediate relic collection, with the engine-provided point delta.
        rank += 10.0 * (next_state.score_of(mover) - state.score_of(mover))

        # Prefer actions that reduce the opponent's escape options, while
        # preserving our own future mobility.
        rival_moves_after = len(world.movement_actions_for(next_state, rival))
        mover_moves_after = len(world.movement_actions_for(next_state, mover))
        rank += 2.1 * (rival_moves_before - rival_moves_after)
        rank += 0.35 * (mover_moves_after - mover_moves_before)

        # Quake-specific tactical ordering: cracked opponent-adjacent tiles
        # collapse immediately; a Quake that traps the rival was handled above.
        if action == "QUAKE":
            collapsing = sum(
                1
                for idx in world.quake_targets(state, mover)
                if world.tile_stability(state, idx) == 1
            )
            rank += 0.8 * collapsing

        destination = world.action_destination(state, action)
        if destination is not None:
            rank += 0.45 * world.tile_stability(next_state, destination)
            if world.is_shrine(destination):
                rank += 0.25 + 1.5 * late_game

        # Do not spend a scarce Vault charge without a tactical benefit.
        rank -= 0.7 * max(
            0, state.vaults_of(mover) - next_state.vaults_of(mover)
        )
        scored_actions.append((rank, action))

    # Python's sort is stable, so equal-ranked moves retain engine order.
    scored_actions.sort(key=lambda item: item[0], reverse=True)
    return [action for _, action in scored_actions]


def minimax_search(
    world: CinderWorld,
    state: CinderState,
    depth: int,
    perspective: int,
) -> Tuple[str, float, int]:
    """Depth-limited Minimax; nodes count leaf and cutoff evaluations only."""
    if depth < 1:
        raise ValueError("depth must be >= 1")

    nodes_evaluated = 0

    def recurse(cur: CinderState, remaining_depth: int) -> float:
        nonlocal nodes_evaluated
        # Check terminal before asking the world for legal actions.
        if remaining_depth == 0 or world.is_terminal(cur):
            nodes_evaluated += 1
            return evaluate_state(world, cur, perspective)

        actions = world.legal_actions(cur)
        if cur.turn == perspective:
            best_value = -math.inf
            for action in actions:
                child = world.apply_action(cur, action)
                value = recurse(child, remaining_depth - 1)
                if value > best_value:
                    best_value = value
            return best_value

        best_value = math.inf
        for action in actions:
            child = world.apply_action(cur, action)
            value = recurse(child, remaining_depth - 1)
            if value < best_value:
                best_value = value
        return best_value

    if world.is_terminal(state):
        nodes_evaluated = 1
        return "", evaluate_state(world, state, perspective), nodes_evaluated

    root_actions = world.legal_actions(state)
    maximizing_root = state.turn == perspective
    best_action = root_actions[0]
    best_score = -math.inf if maximizing_root else math.inf

    for action in root_actions:
        child = world.apply_action(state, action)
        score = recurse(child, depth - 1)
        if (maximizing_root and score > best_score) or (
            not maximizing_root and score < best_score
        ):
            best_score = score
            best_action = action

    return best_action, best_score, nodes_evaluated


def alpha_beta_search(
    world: CinderWorld,
    state: CinderState,
    depth: int,
    perspective: int,
) -> Tuple[str, float, int]:
    """Depth-limited Minimax with alpha-beta pruning and tactical move ordering."""
    if depth < 1:
        raise ValueError("depth must be >= 1")

    nodes_evaluated = 0

    def recurse(
        cur: CinderState, remaining_depth: int, alpha: float, beta: float
    ) -> float:
        nonlocal nodes_evaluated
        if remaining_depth == 0 or world.is_terminal(cur):
            nodes_evaluated += 1
            return evaluate_state(world, cur, perspective)

        actions = ordered_actions(world, cur, perspective)
        if cur.turn == perspective:
            value = -math.inf
            for action in actions:
                child = world.apply_action(cur, action)
                value = max(value, recurse(child, remaining_depth - 1, alpha, beta))
                if value >= beta:
                    break
                alpha = max(alpha, value)
            return value

        value = math.inf
        for action in actions:
            child = world.apply_action(cur, action)
            value = min(value, recurse(child, remaining_depth - 1, alpha, beta))
            if value <= alpha:
                break
            beta = min(beta, value)
        return value

    if world.is_terminal(state):
        nodes_evaluated = 1
        return "", evaluate_state(world, state, perspective), nodes_evaluated

    root_actions = ordered_actions(world, state, perspective)
    maximizing_root = state.turn == perspective
    best_action = root_actions[0]
    best_score = -math.inf if maximizing_root else math.inf
    alpha, beta = -math.inf, math.inf

    for action in root_actions:
        child = world.apply_action(state, action)
        score = recurse(child, depth - 1, alpha, beta)
        if (maximizing_root and score > best_score) or (
            not maximizing_root and score < best_score
        ):
            best_score = score
            best_action = action

        # Update the root bound after every child, as required for pruning.
        if maximizing_root:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_action, best_score, nodes_evaluated


def expectimax_search(
    world: CinderWorld,
    state: CinderState,
    depth: int,
    perspective: int,
) -> Tuple[str, float, int]:
    """Depth-limited Expectimax with uniformly random opponent actions."""
    if depth < 1:
        raise ValueError("depth must be >= 1")

    nodes_evaluated = 0

    def recurse(cur: CinderState, remaining_depth: int) -> float:
        nonlocal nodes_evaluated
        if remaining_depth == 0 or world.is_terminal(cur):
            nodes_evaluated += 1
            return evaluate_state(world, cur, perspective)

        actions = world.legal_actions(cur)
        if cur.turn == perspective:
            best_value = -math.inf
            for action in actions:
                child = world.apply_action(cur, action)
                value = recurse(child, remaining_depth - 1)
                if value > best_value:
                    best_value = value
            return best_value

        # Chance node: every legal opponent action is assumed equally likely.
        total = 0.0
        for action in actions:
            child = world.apply_action(cur, action)
            total += recurse(child, remaining_depth - 1)
        return total / len(actions)

    if world.is_terminal(state):
        nodes_evaluated = 1
        return "", evaluate_state(world, state, perspective), nodes_evaluated

    root_actions = world.legal_actions(state)
    best_action = root_actions[0]
    best_score = -math.inf

    # The assignment's root convention is that perspective is the player
    # to move.  Retain a deterministic fallback for an out-of-contract root.
    for action in root_actions:
        child = world.apply_action(state, action)
        score = recurse(child, depth - 1)
        if score > best_score:
            best_score = score
            best_action = action

    return best_action, best_score, nodes_evaluated

def choose_ai_action(
    world: CinderWorld,
    state: CinderState,
    algorithm: str,
    perspective: int,
    depth_offset: int = 0,
) -> SearchReport:
    """Dispatch to the selected adversarial search algorithm and time it."""
    base = BASE_DEPTHS.get(algorithm, 3)
    depth = max(1, base + depth_offset)
    start = time.perf_counter()

    if algorithm == "Minimax":
        action, score, nodes = minimax_search(world, state, depth, perspective)
    elif algorithm == "Alpha-Beta":
        action, score, nodes = alpha_beta_search(world, state, depth, perspective)
    elif algorithm == "Expectimax":
        action, score, nodes = expectimax_search(world, state, depth, perspective)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return SearchReport(algorithm, action, score, nodes, depth, elapsed_ms)


# =============================================================================
# PYGAME INTERACTIVE GUI 
# =============================================================================

@dataclass
class Button:
    rect: "pygame.Rect"
    label: str
    command: str

    def contains(self, pos: Tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)


@dataclass
class MoveAnim:
    side: int
    start_px: Pixel
    end_px: Pixel
    is_vault: bool
    age: float = 0.0
    duration: float = 0.24


@dataclass
class QuakeWave:
    center: Pixel
    color: Tuple[int, int, int]
    age: float = 0.0
    duration: float = 0.42


@dataclass
class ScorePopup:
    pos: Pixel
    text: str
    color: Tuple[int, int, int]
    age: float = 0.0
    duration: float = 0.85


class CinderfallGame:
    BG_COLOR = (13, 16, 24)
    HEADER_BG = (10, 13, 20)
    PANEL_BG = (16, 20, 30)
    BORDER_COL = (48, 64, 86)

    SOLARIS_COL = (66, 224, 245)
    SOLARIS_DARK = (18, 66, 82)
    VESPER_COL = (255, 92, 138)
    VESPER_DARK = (86, 24, 48)

    def __init__(self, screen: "pygame.Surface") -> None:
        self.screen = screen
        self.world = CinderWorld()
        self.title_font = pygame.font.SysFont("segoeui", 26, bold=True)
        self.med_font = pygame.font.SysFont("segoeui", 17, bold=True)
        self.font = pygame.font.SysFont("segoeui", 15)
        self.small_font = pygame.font.SysFont("segoeui", 13)
        self.score_font = pygame.font.SysFont("segoeui", 28, bold=True)
        self.banner_font = pygame.font.SysFont("segoeui", 40, bold=True)

        self.state = self.world.initial_state()
        self.history: List[CinderState] = []

        self.controls: List[str] = ["Manual", "AI"]
        self.algorithms: List[str] = ["Minimax", "Alpha-Beta"]
        self.depth_offset = 0
        self.paused = False
        self.show_guide = False

        self.ai_report: Optional[SearchReport] = None
        self.last_action_text = "-"
        self.status = "Solaris manual turn — click a glowing hex"
        self.clock_accum = 0.0
        self.ai_delay = 0.0
        self.hover_hex: Optional[int] = None

        self.move_anim: Optional[MoveAnim] = None
        self.quake_waves: List[QuakeWave] = []
        self.popups: List[ScorePopup] = []

        self.buttons = self._build_buttons()

    def _build_buttons(self) -> List[Button]:
        grid = [
            [("P1:Man", "P0_Manual"), ("P1:Mini", "P0_Minimax"), ("P1:A-B", "P0_Alpha-Beta"), ("P1:Exp", "P0_Expectimax")],
            [("P2:Man", "P1_Manual"), ("P2:Mini", "P1_Minimax"), ("P2:A-B", "P1_Alpha-Beta"), ("P2:Exp", "P1_Expectimax")],
            [("Quake", "QUAKE"), ("Pause", "PAUSE"), ("Step AI", "STEP"), ("Reset", "RESET")],
            [("Depth -", "DEPTH_DEC"), ("Depth +", "DEPTH_INC"), ("Undo", "UNDO"), ("Guide", "GUIDE")],
        ]
        out: List[Button] = []
        x0 = PANEL_X + 20
        y0 = 238
        bw, bh = 82, 36
        gx, gy = 90, 44
        for r_idx, row in enumerate(grid):
            for c_idx, (label, cmd) in enumerate(row):
                rect = pygame.Rect(x0 + c_idx * gx, y0 + r_idx * gy, bw, bh)
                out.append(Button(rect, label, cmd))
        return out

    def side_name(self, side: int) -> str:
        return "Solaris" if side == SOLARIS else "Vesper"

    def reset(self) -> None:
        self.state = self.world.initial_state()
        self.history.clear()
        self.ai_report = None
        self.last_action_text = "-"
        self.paused = False
        self.ai_delay = 0.25 if self.controls[self.state.turn] == "AI" else 0.0
        self.move_anim = None
        self.quake_waves.clear()
        self.popups.clear()
        self.refresh_status()

    def undo(self) -> None:
        if not self.history:
            self.status = "Nothing to undo"
            return
        self.state = self.history.pop()
        self.move_anim = None
        self.quake_waves.clear()
        self.popups.clear()
        self.ai_delay = 0.0
        if self.controls[self.state.turn] == "AI":
            self.paused = True
            self.status = f"Undid 1 ply (Paused on {self.side_name(self.state.turn)} AI)"
        else:
            self.refresh_status()

    def set_manual(self, side: int) -> None:
        self.controls[side] = "Manual"
        if self.state.turn == side:
            self.ai_delay = 0.0
        self.refresh_status()

    def set_algorithm(self, side: int, algo: str) -> None:
        self.controls[side] = "AI"
        self.algorithms[side] = algo
        if self.state.turn == side and not self.world.is_terminal(self.state) and not self.paused:
            self.ai_delay = 0.18
        self.refresh_status()

    def adjust_depth(self, delta: int) -> None:
        self.depth_offset = max(-2, min(2, self.depth_offset + delta))
        self.status = f"Depth offset set to {self.depth_offset:+d}"

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        if not self.paused and self.controls[self.state.turn] == "AI" and not self.world.is_terminal(self.state):
            self.ai_delay = 0.15
        self.refresh_status()

    def refresh_status(self) -> None:
        if self.world.is_terminal(self.state):
            s0, s1, reason = self.world.final_scores(self.state)
            if s0 > s1:
                self.status = f"Solaris wins ({s0}-{s1}) — {reason}"
            elif s1 > s0:
                self.status = f"Vesper wins ({s1}-{s0}) — {reason}"
            else:
                self.status = f"Draw ({s0}-{s1}) — {reason}"
            return
        side = self.state.turn
        name = self.side_name(side)
        if self.controls[side] == "Manual":
            self.status = f"{name} manual turn — click a highlighted hex"
        elif self.paused:
            self.status = f"Paused on {name} AI ({self.algorithms[side]})"
        else:
            self.status = f"{name} AI ({self.algorithms[side]}) thinking..."

    def animation_busy(self) -> bool:
        return self.move_anim is not None

    def manual_destination_map(self) -> Dict[int, str]:
        """Map clickable destination hex index -> legal action for manual turn."""
        if self.world.is_terminal(self.state):
            return {}
        if self.controls[self.state.turn] != "Manual":
            return {}
        mapping: Dict[int, str] = {}
        for act in self.world.legal_actions(self.state):
            dest = self.world.action_destination(self.state, act)
            if dest is not None:
                mapping[dest] = act
        return mapping

    def execute_action(self, action: str, actor_label: str) -> None:
        old_state = self.state
        side = old_state.turn
        self.history.append(old_state)
        new_state = self.world.apply_action(old_state, action)

        if action == "QUAKE":
            opp_center = self.world.centers[old_state.pos_of(1 - side)]
            col = self.SOLARIS_COL if side == SOLARIS else self.VESPER_COL
            self.quake_waves.append(QuakeWave(opp_center, col))
        else:
            start_px = self.world.centers[old_state.pos_of(side)]
            end_px = self.world.centers[new_state.pos_of(side)]
            self.move_anim = MoveAnim(
                side=side,
                start_px=start_px,
                end_px=end_px,
                is_vault=action.startswith("VAULT_"),
                duration=0.30 if action.startswith("VAULT_") else 0.22,
            )
            gained = new_state.score_of(side) - old_state.score_of(side)
            if gained > 0:
                col = (255, 224, 96) if gained >= 4 else ((255, 110, 140) if gained == 2 else (255, 196, 84))
                self.popups.append(ScorePopup(end_px, f"+{gained}", col))

        self.state = new_state
        self.last_action_text = f"{actor_label}: {ACTION_LABELS[action]}"
        if not self.world.is_terminal(self.state) and self.controls[self.state.turn] == "AI" and not self.paused:
            self.ai_delay = 0.30
        self.refresh_status()

    def trigger_manual_action(self, action: str) -> None:
        if self.animation_busy() or self.world.is_terminal(self.state):
            return
        side = self.state.turn
        if self.controls[side] != "Manual":
            self.status = f"{self.side_name(side)} is AI-controlled"
            return
        if action not in self.world.legal_actions(self.state):
            self.status = f"{ACTION_LABELS.get(action, action)} is not legal right now"
            return
        self.execute_action(action, self.side_name(side))

    def run_ai_turn(self, force_step: bool = False) -> None:
        if self.animation_busy() or self.world.is_terminal(self.state):
            return
        side = self.state.turn
        if self.controls[side] != "AI":
            if force_step:
                self.status = f"Current turn ({self.side_name(side)}) is Manual"
            return
        algo = self.algorithms[side]
        try:
            report = choose_ai_action(self.world, self.state, algo, side, self.depth_offset)
        except NotImplementedError as exc:
            self.controls[side] = "Manual"
            self.ai_report = SearchReport(algo, "QUAKE", 0.0, 0, 0, 0.0)
            self.status = str(exc) or f"{algo} not implemented yet"
            return
        self.ai_report = report
        self.execute_action(report.action, f"{self.side_name(side)} AI")

    def pick_hex_at(self, pos: Tuple[int, int]) -> Optional[int]:
        mx, my = pos
        best_idx: Optional[int] = None
        best_d2 = (HEX_SIZE * 0.92) ** 2
        for idx, (cx, cy) in enumerate(self.world.centers):
            d2 = (mx - cx) ** 2 + (my - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_idx = idx
        return best_idx

    def handle_command(self, cmd: str) -> None:
        if cmd == "RESET":
            self.reset()
        elif cmd == "UNDO":
            self.undo()
        elif cmd == "GUIDE":
            self.show_guide = not self.show_guide
        elif cmd == "PAUSE":
            self.toggle_pause()
        elif cmd == "STEP":
            self.run_ai_turn(force_step=True)
        elif cmd == "QUAKE":
            self.trigger_manual_action("QUAKE")
        elif cmd == "DEPTH_DEC":
            self.adjust_depth(-1)
        elif cmd == "DEPTH_INC":
            self.adjust_depth(1)
        elif cmd == "P0_Manual":
            self.set_manual(SOLARIS)
        elif cmd == "P1_Manual":
            self.set_manual(VESPER)
        elif cmd.startswith("P0_"):
            self.set_algorithm(SOLARIS, cmd[3:])
        elif cmd.startswith("P1_"):
            self.set_algorithm(VESPER, cmd[3:])

    def handle_event(self, event: "pygame.event.Event") -> bool:
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.hover_hex = self.pick_hex_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for btn in self.buttons:
                if btn.contains(event.pos):
                    self.handle_command(btn.command)
                    return True
            clicked_hex = self.pick_hex_at(event.pos)
            if clicked_hex is not None:
                dest_map = self.manual_destination_map()
                if clicked_hex in dest_map:
                    self.trigger_manual_action(dest_map[clicked_hex])
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            elif event.key == pygame.K_r:
                self.reset()
            elif event.key == pygame.K_u:
                self.undo()
            elif event.key == pygame.K_h:
                self.show_guide = not self.show_guide
            elif event.key == pygame.K_q:
                self.trigger_manual_action("QUAKE")
            elif event.key == pygame.K_SPACE:
                self.toggle_pause()
            elif event.key == pygame.K_n:
                self.run_ai_turn(force_step=True)
            elif event.key == pygame.K_MINUS:
                self.adjust_depth(-1)
            elif event.key == pygame.K_EQUALS:
                self.adjust_depth(1)
            elif event.key == pygame.K_1:
                self.set_manual(SOLARIS)
            elif event.key == pygame.K_2:
                self.set_algorithm(SOLARIS, "Minimax")
            elif event.key == pygame.K_3:
                self.set_algorithm(SOLARIS, "Alpha-Beta")
            elif event.key == pygame.K_4:
                self.set_algorithm(SOLARIS, "Expectimax")
            elif event.key == pygame.K_5:
                self.set_manual(VESPER)
            elif event.key == pygame.K_6:
                self.set_algorithm(VESPER, "Minimax")
            elif event.key == pygame.K_7:
                self.set_algorithm(VESPER, "Alpha-Beta")
            elif event.key == pygame.K_8:
                self.set_algorithm(VESPER, "Expectimax")
        return True

    def update(self, dt: float) -> None:
        self.clock_accum += dt

        if self.move_anim is not None:
            self.move_anim.age += dt
            if self.move_anim.age >= self.move_anim.duration:
                self.move_anim = None

        alive_waves: List[QuakeWave] = []
        for w in self.quake_waves:
            w.age += dt
            if w.age < w.duration:
                alive_waves.append(w)
        self.quake_waves = alive_waves

        alive_popups: List[ScorePopup] = []
        for p in self.popups:
            p.age += dt
            if p.age < p.duration:
                alive_popups.append(p)
        self.popups = alive_popups

        if self.animation_busy() or self.paused or self.world.is_terminal(self.state):
            return

        if self.controls[self.state.turn] == "AI":
            if self.ai_delay > 0.0:
                self.ai_delay -= dt
            if self.ai_delay <= 0.0:
                self.run_ai_turn()

    # -------------------------------------------------------------------------
    # Drawing Helpers
    # -------------------------------------------------------------------------

    def draw(self) -> None:
        self.screen.fill(self.BG_COLOR)
        self.draw_header()
        self.draw_board()
        self.draw_panel()
        self.draw_end_overlay()
        pygame.display.flip()

    def draw_header(self) -> None:
        pygame.draw.rect(self.screen, self.HEADER_BG, (0, 0, PANEL_X, 76))
        pygame.draw.line(self.screen, self.BORDER_COL, (0, 76), (PANEL_X, 76), 2)

        title = self.title_font.render("Cinderfall: Hex Dominion", True, (240, 245, 255))
        sub = self.small_font.render(
            "Volcanic Island Relic & Isolation Search Arena", True, (148, 166, 192)
        )
        self.screen.blit(title, (24, 14))
        self.screen.blit(sub, (26, 48))

        # Turn / Relic badges
        relics_left = bin(self.state.relic_mask).count("1")
        badge_rect1 = pygame.Rect(486, 20, 114, 36)
        badge_rect2 = pygame.Rect(610, 20, 116, 36)
        for rect, text, col in (
            (badge_rect1, f"PLY {self.state.ply}/{MAX_PLIES}", (175, 210, 255)),
            (badge_rect2, f"RELICS: {relics_left}", (255, 212, 110)),
        ):
            pygame.draw.rect(self.screen, (22, 29, 44), rect, border_radius=8)
            pygame.draw.rect(self.screen, (58, 78, 106), rect, 1, border_radius=8)
            surf = self.med_font.render(text, True, col)
            self.screen.blit(surf, surf.get_rect(center=rect.center))

    def draw_board(self) -> None:
        frame = pygame.Rect(16, 86, PANEL_X - 32, HEIGHT - 102)
        pygame.draw.rect(self.screen, (11, 14, 22), frame, border_radius=12)
        pygame.draw.rect(self.screen, (42, 56, 78), frame, 2, border_radius=12)

        dest_map = self.manual_destination_map()
        pulse = 0.5 + 0.5 * math.sin(self.clock_accum * 4.5)

        for idx, center in enumerate(self.world.centers):
            self._draw_hex_tile(idx, center, pulse, dest_map)

        self._draw_relics(pulse)
        self._draw_hover_arc(dest_map)
        self._draw_units()
        self._draw_effects()
        self._draw_legend()

    def _draw_hex_tile(
        self,
        idx: int,
        center: Pixel,
        pulse: float,
        dest_map: Dict[int, str],
    ) -> None:
        outer = hex_corners(center, HEX_SIZE - 2)
        inner = hex_corners(center, HEX_SIZE - 6)
        stab = self.world.tile_stability(self.state, idx)
        is_pillar = self.world.is_pillar(idx)
        is_shrine = self.world.is_shrine(idx)

        if is_pillar:
            fill = (32, 36, 48)
            border = (78, 86, 108)
            pygame.draw.polygon(self.screen, fill, outer)
            pygame.draw.polygon(self.screen, border, outer, 2)
            # Raised obsidian spire polygon
            spire = hex_corners((center[0], center[1] - 3), HEX_SIZE * 0.56)
            pygame.draw.polygon(self.screen, (52, 58, 76), spire)
            pygame.draw.polygon(self.screen, (112, 124, 152), spire, 2)
            pygame.draw.line(self.screen, (150, 165, 195), spire[4], spire[1], 1)
            return

        if stab == 0:
            # Molten magma fissure
            glow = int(20 * pulse)
            fill = (52 + glow, 16 + glow // 3, 14)
            pygame.draw.polygon(self.screen, fill, outer)
            pygame.draw.polygon(self.screen, (130 + glow, 42, 22), outer, 2)
            # Glowing lava vein
            cx, cy = center
            pygame.draw.line(
                self.screen,
                (235, 102 + glow, 36),
                (cx - 14, cy - 6),
                (cx + 12, cy + 8),
                2,
            )
            pygame.draw.line(
                self.screen,
                (255, 155, 58),
                (cx - 4, cy + 12),
                (cx + 10, cy - 10),
                1,
            )
            return

        if is_shrine:
            fill = (36, 48, 66)
            border = (232, 196, 98)
            pygame.draw.polygon(self.screen, fill, outer)
            pygame.draw.polygon(self.screen, (46, 62, 86), inner)
            pygame.draw.polygon(self.screen, border, outer, 2)
            pygame.draw.circle(
                self.screen,
                (235, 202, 108),
                (int(center[0]), int(center[1])),
                int(HEX_SIZE * 0.54),
                1,
            )
        elif stab == 2:
            # Solid basalt hex
            fill = (36, 44, 60)
            border = (74, 92, 118)
            pygame.draw.polygon(self.screen, fill, outer)
            pygame.draw.polygon(self.screen, (43, 53, 72), inner)
            pygame.draw.polygon(self.screen, border, outer, 2)
        else:
            # Cracked hex (1 step from collapsing into magma)
            fill = (68, 42, 40)
            border = (218, 120, 62)
            pygame.draw.polygon(self.screen, fill, outer)
            pygame.draw.polygon(self.screen, border, outer, 2)
            cx, cy = center
            crack_col = (242, 134, 68)
            pygame.draw.lines(
                self.screen,
                crack_col,
                False,
                [(cx - 18, cy - 10), (cx - 4, cy + 2), (cx + 16, cy - 8)],
                2,
            )
            pygame.draw.lines(
                self.screen,
                crack_col,
                False,
                [(cx - 4, cy + 2), (cx + 4, cy + 16)],
                2,
            )

        # Highlight legal manual destinations
        if idx in dest_map:
            act = dest_map[idx]
            is_hover = idx == self.hover_hex
            is_vault = act.startswith("VAULT_")
            col = (255, 214, 96) if is_vault else (
                self.SOLARIS_COL if self.state.turn == SOLARIS else self.VESPER_COL
            )
            width = 4 if is_hover else 2
            pygame.draw.polygon(self.screen, col, hex_corners(center, HEX_SIZE - 4), width)
            if is_vault:
                tag = self.small_font.render("VAULT", True, (255, 226, 128))
                self.screen.blit(tag, tag.get_rect(center=(int(center[0]), int(center[1] + 22))))

    def _draw_relics(self, pulse: float) -> None:
        bob = math.sin(self.clock_accum * 3.6) * 2.5
        for k, h_idx in enumerate(self.world.relic_hexes):
            if not (self.state.relic_mask & (1 << k)):
                continue
            cx, cy = self.world.centers[h_idx]
            cy += bob
            kind = self.world.relic_kinds[k]
            val = self.world.relic_values[k]

            if kind == "crown":
                # Golden radiant Crown Core (+4)
                r = 16 + int(2 * pulse)
                pts = [
                    (cx, cy - r),
                    (cx + r * 0.72, cy - r * 0.25),
                    (cx + r * 0.55, cy + r * 0.8),
                    (cx - r * 0.55, cy + r * 0.8),
                    (cx - r * 0.72, cy - r * 0.25),
                ]
                pygame.draw.polygon(self.screen, (255, 206, 64), pts)
                pygame.draw.polygon(self.screen, (255, 248, 196), pts, 2)
                lbl = self.small_font.render(f"+{val}", True, (30, 22, 6))
                self.screen.blit(lbl, lbl.get_rect(center=(int(cx), int(cy + 2))))
            elif kind == "ruby":
                # Ruby Relic (+2)
                r = 13
                pts = [
                    (cx, cy - r),
                    (cx + r * 0.85, cy),
                    (cx, cy + r),
                    (cx - r * 0.85, cy),
                ]
                pygame.draw.polygon(self.screen, (238, 66, 118), pts)
                pygame.draw.polygon(self.screen, (255, 198, 218), pts, 2)
                lbl = self.small_font.render(f"+{val}", True, (255, 245, 248))
                self.screen.blit(lbl, lbl.get_rect(center=(int(cx), int(cy))))
            else:
                # Amber Shard (+1)
                r = 10
                pts = [
                    (cx, cy - r),
                    (cx + r * 0.75, cy),
                    (cx, cy + r),
                    (cx - r * 0.75, cy),
                ]
                pygame.draw.polygon(self.screen, (245, 174, 58), pts)
                pygame.draw.polygon(self.screen, (255, 232, 168), pts, 2)

    def _draw_hover_arc(self, dest_map: Dict[int, str]) -> None:
        if self.hover_hex is None or self.hover_hex not in dest_map:
            return
        act = dest_map[self.hover_hex]
        if not act.startswith("VAULT_"):
            return
        start = self.world.centers[self.state.pos_of(self.state.turn)]
        end = self.world.centers[self.hover_hex]
        pts = []
        steps = 16
        for i in range(steps + 1):
            t = i / steps
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t - math.sin(t * math.pi) * 28
            pts.append((x, y))
        pygame.draw.lines(self.screen, (255, 224, 112), False, pts, 3)

    def _unit_pixel(self, side: int) -> Pixel:
        if self.move_anim is not None and self.move_anim.side == side:
            t = min(1.0, self.move_anim.age / self.move_anim.duration)
            ease = t * t * (3.0 - 2.0 * t)
            sx, sy = self.move_anim.start_px
            ex, ey = self.move_anim.end_px
            arc = 34.0 if self.move_anim.is_vault else 10.0
            x = sx + (ex - sx) * ease
            y = sy + (ey - sy) * ease - math.sin(t * math.pi) * arc
            return (x, y)
        return self.world.centers[self.state.pos_of(side)]

    def _draw_units(self) -> None:
        for side, main_col, ring_col, tag in (
            (SOLARIS, self.SOLARIS_COL, (190, 250, 255), "S"),
            (VESPER, self.VESPER_COL, (255, 200, 220), "V"),
        ):
            cx, cy = self._unit_pixel(side)
            active = (not self.world.is_terminal(self.state)) and (self.state.turn == side)
            if active:
                r_pulse = 24 + int(math.sin(self.clock_accum * 6.0) * 2.5)
                pygame.draw.circle(self.screen, main_col, (int(cx), int(cy)), r_pulse, 2)
            # Shadow
            pygame.draw.circle(self.screen, (8, 10, 16), (int(cx), int(cy + 4)), 18)
            # Token body
            pygame.draw.circle(self.screen, main_col, (int(cx), int(cy)), 17)
            pygame.draw.circle(self.screen, (18, 22, 34), (int(cx), int(cy)), 13)
            pygame.draw.circle(self.screen, ring_col, (int(cx), int(cy)), 17, 2)
            glyph = self.med_font.render(tag, True, ring_col)
            self.screen.blit(glyph, glyph.get_rect(center=(int(cx), int(cy))))

    def _draw_effects(self) -> None:
        for w in self.quake_waves:
            t = w.age / w.duration
            radius = int(18 + t * (HEX_SIZE * 2.3))
            cx, cy = int(w.center[0]), int(w.center[1])
            width = max(1, int(5 * (1.0 - t)))
            pygame.draw.circle(self.screen, w.color, (cx, cy), radius, width)

        for p in self.popups:
            t = p.age / p.duration
            x = int(p.pos[0])
            y = int(p.pos[1] - 18 - t * 28)
            surf = self.med_font.render(p.text, True, p.color)
            self.screen.blit(surf, surf.get_rect(center=(x, y)))

    def _draw_legend(self) -> None:
        items = [
            ((43, 53, 72), (74, 92, 118), "Solid"),
            ((68, 42, 40), (218, 120, 62), "Cracked"),
            ((64, 20, 16), (145, 48, 24), "Magma"),
            ((36, 48, 66), (232, 196, 98), "Shrine (+1 end)"),
            ((52, 58, 76), (112, 124, 152), "Pillar"),
        ]
        x = 32
        y = HEIGHT - 38
        for fill, border, label in items:
            r = pygame.Rect(x, y, 14, 14)
            pygame.draw.rect(self.screen, fill, r, border_radius=3)
            pygame.draw.rect(self.screen, border, r, 2, border_radius=3)
            txt = self.small_font.render(label, True, (165, 182, 206))
            self.screen.blit(txt, (x + 20, y - 1))
            x += 28 + txt.get_width() + 14

    def draw_panel(self) -> None:
        pygame.draw.rect(self.screen, self.PANEL_BG, (PANEL_X, 0, PANEL_W, HEIGHT))
        pygame.draw.line(self.screen, self.BORDER_COL, (PANEL_X, 0), (PANEL_X, HEIGHT), 2)

        self._draw_player_cards()
        self._draw_status_banner()
        self._draw_buttons()
        self._draw_info_box()

    def _draw_player_cards(self) -> None:
        card_specs = (
            (SOLARIS, PANEL_X + 20, "SOLARIS (P1)", self.SOLARIS_COL, self.SOLARIS_DARK),
            (VESPER, PANEL_X + 202, "VESPER (P2)", self.VESPER_COL, self.VESPER_DARK),
        )
        for side, x, title, col, dark in card_specs:
            rect = pygame.Rect(x, 18, 170, 164)
            active = (not self.world.is_terminal(self.state)) and (self.state.turn == side)
            bg = dark if active else (22, 28, 42)
            border = col if active else (56, 72, 96)
            pygame.draw.rect(self.screen, bg, rect, border_radius=10)
            pygame.draw.rect(self.screen, border, rect, 2 if active else 1, border_radius=10)

            name_surf = self.med_font.render(title, True, col)
            self.screen.blit(name_surf, (x + 12, rect.y + 10))

            sc = self.state.score_of(side)
            sc_surf = self.score_font.render(f"{sc} pts", True, (242, 247, 255))
            self.screen.blit(sc_surf, (x + 12, rect.y + 34))

            ctrl_str = "Manual" if self.controls[side] == "Manual" else f"AI: {self.algorithms[side]}"
            self.screen.blit(self.small_font.render(ctrl_str, True, (206, 222, 240)), (x + 12, rect.y + 74))

            vaults = self.state.vaults_of(side)
            v_str = f"Vaults: {vaults}/{START_VAULTS}"
            self.screen.blit(self.small_font.render(v_str, True, (255, 220, 128)), (x + 12, rect.y + 96))

            cd = self.state.quake_cd_of(side)
            q_str = "Quake: READY" if cd == 0 else f"Quake CD: {cd}"
            q_col = (128, 245, 176) if cd == 0 else (164, 176, 198)
            self.screen.blit(self.small_font.render(q_str, True, q_col), (x + 12, rect.y + 118))

            moves = len(self.world.movement_actions_for(self.state, side))
            m_col = (255, 118, 118) if moves <= 1 else (175, 198, 222)
            self.screen.blit(self.small_font.render(f"Mobility: {moves}", True, m_col), (x + 12, rect.y + 140))

    def _draw_status_banner(self) -> None:
        rect = pygame.Rect(PANEL_X + 20, 194, PANEL_W - 40, 32)
        pygame.draw.rect(self.screen, (22, 30, 46), rect, border_radius=7)
        pygame.draw.rect(self.screen, (60, 84, 112), rect, 1, border_radius=7)
        surf = self.small_font.render(self.status[:52], True, (152, 232, 255))
        self.screen.blit(surf, surf.get_rect(center=rect.center))

    def _draw_buttons(self) -> None:
        mouse = pygame.mouse.get_pos()
        quake_legal = (
            not self.world.is_terminal(self.state)
            and self.controls[self.state.turn] == "Manual"
            and "QUAKE" in self.world.legal_actions(self.state)
        )
        for btn in self.buttons:
            cmd = btn.command
            label = btn.label
            active = False
            accent = (108, 228, 255)

            if cmd == "P0_Manual":
                active = self.controls[SOLARIS] == "Manual"
                accent = self.SOLARIS_COL
            elif cmd.startswith("P0_"):
                active = self.controls[SOLARIS] == "AI" and self.algorithms[SOLARIS] == cmd[3:]
                accent = self.SOLARIS_COL
            elif cmd == "P1_Manual":
                active = self.controls[VESPER] == "Manual"
                accent = self.VESPER_COL
            elif cmd.startswith("P1_"):
                active = self.controls[VESPER] == "AI" and self.algorithms[VESPER] == cmd[3:]
                accent = self.VESPER_COL
            elif cmd == "PAUSE":
                label = "Run" if self.paused else "Pause"
                active = self.paused
                accent = (255, 206, 92)
            elif cmd == "GUIDE":
                label = "AI Log" if self.show_guide else "Guide"
                active = self.show_guide
                accent = (152, 238, 178)
            elif cmd == "QUAKE":
                active = quake_legal
                accent = (255, 148, 82)

            hover = btn.contains(mouse)
            fill = (38, 62, 86) if active else (24, 32, 48)
            if hover:
                fill = (46, 74, 102)
            border = accent if (active or hover) else (64, 82, 108)
            pygame.draw.rect(self.screen, fill, btn.rect, border_radius=7)
            pygame.draw.rect(self.screen, border, btn.rect, 2 if active else 1, border_radius=7)
            txt = self.small_font.render(label, True, (235, 244, 255))
            self.screen.blit(txt, txt.get_rect(center=btn.rect.center))

    def _draw_info_box(self) -> None:
        box = pygame.Rect(PANEL_X + 20, 420, PANEL_W - 40, HEIGHT - 438)
        pygame.draw.rect(self.screen, (18, 24, 36), box, border_radius=10)
        pygame.draw.rect(self.screen, (52, 70, 96), box, 1, border_radius=10)

        if self.show_guide:
            lines = [
                "How to Play Cinderfall",
                "Goal: Score most points or trap rival (+6).",
                "Relics: Amber +1, Ruby +2, Crown +4.",
                "Leaving a hex cracks it; Cracked -> Magma.",
                "Shrines (gold rings) never crack (+1 at end).",
                "Click glowing hexes to Step or Vault (2 hex).",
                "Vault leaps over Magma, Pillars, or Rival.",
                "Quake (Q): degrades hexes around rival.",
                "P1/P2 rows pick Manual or AI algorithms.",
                "Pause/Step AI/Undo/Depth +/- aid testing.",
                "Keys: Q=Quake, Space=Pause, U=Undo, R=Reset.",
            ]
        else:
            d_m = max(1, BASE_DEPTHS["Minimax"] + self.depth_offset)
            d_e = max(1, BASE_DEPTHS["Expectimax"] + self.depth_offset)
            d_a = max(1, BASE_DEPTHS["Alpha-Beta"] + self.depth_offset)
            lines = [
                "AI Telemetry & Match Log",
                f"Last Move: {self.last_action_text}",
                f"P1 Solaris: {self.controls[0]} ({self.algorithms[0]})",
                f"P2 Vesper:  {self.controls[1]} ({self.algorithms[1]})",
                f"Depths -> Mini:{d_m}  Exp:{d_e}  A-B:{d_a}",
                "----------------------------------------",
            ]
            if self.ai_report is not None:
                r = self.ai_report
                lines += [
                    f"Algorithm: {r.algorithm}",
                    f"Chosen Action: {ACTION_LABELS.get(r.action, r.action)}",
                    f"Eval Score: {r.score:+.1f}",
                    f"Depth: {r.depth}   |   Nodes: {r.nodes:,}",
                    f"Search Time: {r.elapsed_ms:.1f} ms",
                ]
            else:
                lines += [
                    "AI Search Report: waiting for AI turn...",
                    "Tip: Set P1 & P2 to different AI modes",
                    "to compare nodes, speed, and tactics!",
                ]

        for i, line in enumerate(lines[:11]):
            color = (232, 242, 255) if i == 0 else (168, 188, 212)
            surf = self.small_font.render(line, True, color)
            self.screen.blit(surf, (box.x + 14, box.y + 14 + i * 23))

    def draw_end_overlay(self) -> None:
        if not self.world.is_terminal(self.state):
            return
        s0, s1, reason = self.world.final_scores(self.state)
        if s0 > s1:
            headline = "SOLARIS WINS"
            col = self.SOLARIS_COL
        elif s1 > s0:
            headline = "VESPER WINS"
            col = self.VESPER_COL
        else:
            headline = "MATCH DRAW"
            col = (235, 238, 246)

        veil = pygame.Surface((PANEL_X, HEIGHT), pygame.SRCALPHA)
        veil.fill((6, 9, 16, 165))
        self.screen.blit(veil, (0, 0))

        box = pygame.Rect(0, 0, 490, 178)
        box.center = (BOARD_CX, BOARD_CY)
        pygame.draw.rect(self.screen, (16, 22, 34), box, border_radius=12)
        pygame.draw.rect(self.screen, col, box, 3, border_radius=12)

        t_surf = self.banner_font.render(headline, True, col)
        self.screen.blit(t_surf, t_surf.get_rect(center=(box.centerx, box.y + 52)))

        sc_surf = self.med_font.render(
            f"Final Score — Solaris {s0}  :  {s1} Vesper", True, (236, 244, 255)
        )
        self.screen.blit(sc_surf, sc_surf.get_rect(center=(box.centerx, box.y + 100)))

        sub = self.small_font.render(
            f"{reason}  •  Press R or click Reset (U to Undo)", True, (172, 192, 214)
        )
        self.screen.blit(sub, sub.get_rect(center=(box.centerx, box.y + 140)))


def main() -> None:
    if pygame is None:
        raise RuntimeError(
            "Pygame is required to launch the GUI. Install it with: pip install pygame"
        )
    pygame.init()
    pygame.display.set_caption("Cinderfall: Hex Dominion — Adversarial Search")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    game = CinderfallGame(screen)
    clock = pygame.time.Clock()
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            running = game.handle_event(event)
            if not running:
                break
        game.update(dt)
        game.draw()
    pygame.quit()


if __name__ == "__main__":
    main()

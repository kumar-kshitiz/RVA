from pathlib import Path
import json
import math
import os
import random

import cv2
import numpy as np

# Diagnostics never feed the final room compositor.
SAVE_PIPELINE_DEBUG = os.getenv("PIPELINE_SAVE_DEBUG", "1") == "1"


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "output"
    / "07_flooring_layout_v2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# MATERIAL ORIENTATION
# ============================================================
#
# The virtual installer internally works in one canonical
# orientation: plank length runs left -> right.
#
# We then automatically inspect the actual SAM3 material pieces:
#
#     horizontal source planks -> keep layout horizontal
#     vertical source planks   -> rotate final layout 90 degrees
#
# This lets the exact same installer work for arbitrary material
# images without hard-coding row/column direction.

MATERIAL_IMAGE = Path(
    os.environ.get(
        "MATERIAL_IMAGE",
        ROOT / "data" / "materials" / "floor_material2.webp",
    )
)

SAM3_PIECE_LAYOUT_JSON = (
    ROOT
    / "output"
    / "06d_sam3_primary_pieces"
    / "piece_layout.json"
)

# "auto", "horizontal", or "vertical"
ORIENTATION_MODE = "auto"



# ============================================================
# PURPOSE
# ============================================================
#
# This stage does NOT use texture.
#
# It simulates how a flooring installer lays planks row-by-row:
#
# - full planks have one standard length
# - each row starts at a different stagger
# - useful offcuts are reused as later starters
# - adjacent joints are kept apart
# - tiny starter/end pieces are avoided
# - the layout is PERIODIC:
#       left  <-> right
#       top   <-> bottom
#
# Therefore copies of the final rectangle behave like ONE
# continuous floor instead of independent repeated pictures.
#
# After this geometry looks correct, the next stage maps the
# SAM3-confirmed real wood pieces onto these virtual boards.
# ============================================================


# ============================================================
# VIRTUAL PLANK DIMENSIONS
# ============================================================
#
# These are layout units in pixels for the preview.
# Physical dimensions can be substituted later from product
# metadata without changing the algorithm.

PLANK_LENGTH_PX = 760
PLANK_WIDTH_PX = 150


# ============================================================
# PERIODIC SUPERTILE SIZE
# ============================================================
#
# Make width an exact multiple of full plank length.
# That lets one physical board continue through the left/right
# periodic boundary without creating an artificial seam.

PLANK_LENGTHS_ACROSS = 4
ROW_COUNT = 10

TILE_WIDTH_PX = (
    PLANK_LENGTH_PX
    * PLANK_LENGTHS_ACROSS
)

TILE_HEIGHT_PX = (
    PLANK_WIDTH_PX
    * ROW_COUNT
)


# ============================================================
# INSTALLER RULES
# ============================================================

# No very short starter/end cut.
MIN_PIECE_FRACTION = 0.22

MIN_PIECE_PX = int(
    round(
        PLANK_LENGTH_PX
        * MIN_PIECE_FRACTION
    )
)

# Minimum distance between joints in neighboring rows.
MIN_STAGGER_FRACTION = 0.28

MIN_STAGGER_PX = int(
    round(
        PLANK_LENGTH_PX
        * MIN_STAGGER_FRACTION
    )
)

# Also discourage joints in row N from lining up with row N-2.
SECOND_NEIGHBOR_MIN_FRACTION = 0.13

SECOND_NEIGHBOR_MIN_PX = int(
    round(
        PLANK_LENGTH_PX
        * SECOND_NEIGHBOR_MIN_FRACTION
    )
)


# ============================================================
# OFFCUT / STARTER LOGIC
# ============================================================

# Prefer using a valid leftover from a previous row.
OFFCUT_REUSE_BONUS = 0.18

# Keep only useful offcuts.
MAX_OFFCUT_POOL = 12

# Candidate new starter cuts are created automatically from a
# broad set of fractions. The installer chooses the candidate
# giving the strongest layout.
NEW_STARTER_FRACTIONS = [
    0.24,
    0.29,
    0.34,
    0.39,
    0.44,
    0.49,
    0.54,
    0.59,
    0.64,
    0.69,
    0.74,
]


# ============================================================
# SEARCH
# ============================================================

# Try many complete installations and retain the strongest
# CYCLIC layout, including last-row -> first-row staggering.
SEARCH_ATTEMPTS = 1200

RANDOM_SEED = 20260825

TOP_CANDIDATES_PER_ROW = 4


# ============================================================
# DEBUG / PREVIEW
# ============================================================

SEAM_THICKNESS = 3

PREVIEW_REPEAT_X = 2
PREVIEW_REPEAT_Y = 2

JPEG_QUALITY = 97


# ============================================================
# HELPERS
# ============================================================

def circular_distance(
    a,
    b,
    period,
):
    """
    Distance between two joint phases on a repeating plank-length
    circle.
    """

    d = abs(
        float(a)
        -
        float(b)
    )

    return min(
        d,
        period - d,
    )


def normalized_phase(
    value,
):
    return (
        int(
            round(
                value
            )
        )
        % PLANK_LENGTH_PX
    )


def valid_piece_length(
    length,
):
    return (
        MIN_PIECE_PX
        <= length
        <= (
            PLANK_LENGTH_PX
            -
            MIN_PIECE_PX
        )
    )


# ============================================================
# STARTER CANDIDATES
# ============================================================

def build_starter_candidates(
    offcut_pool,
    rng,
):
    """
    Candidate:
        {
            "length": ...,
            "source": "offcut" | "new_cut",
            "offcut_index": ...
        }

    No fixed stagger pattern is assumed.
    """

    candidates = []

    # --------------------------------------------------------
    # Existing useful leftovers first.
    # --------------------------------------------------------

    for index, length in enumerate(
        offcut_pool
    ):
        length = int(
            round(
                length
            )
        )

        if valid_piece_length(
            length
        ):
            candidates.append(
                {
                    "length":
                        length,

                    "source":
                        "offcut",

                    "offcut_index":
                        index,
                }
            )

    # --------------------------------------------------------
    # Possible fresh cuts.
    # --------------------------------------------------------

    for fraction in NEW_STARTER_FRACTIONS:
        length = int(
            round(
                PLANK_LENGTH_PX
                * fraction
            )
        )

        if valid_piece_length(
            length
        ):
            candidates.append(
                {
                    "length":
                        length,

                    "source":
                        "new_cut",

                    "offcut_index":
                        None,
                }
            )

    # Add a few continuous random choices so layouts don't become
    # locked to one small fixed fraction table.
    low = MIN_PIECE_PX
    high = (
        PLANK_LENGTH_PX
        -
        MIN_PIECE_PX
    )

    for _ in range(
        8
    ):
        length = rng.randint(
            low,
            high,
        )

        candidates.append(
            {
                "length":
                    length,

                "source":
                    "new_cut",

                "offcut_index":
                    None,
            }
        )

    # Remove near-duplicates.
    candidates.sort(
        key=lambda item:
            item[
                "length"
            ]
    )

    unique = []

    merge_tolerance = max(
        3,
        int(
            round(
                PLANK_LENGTH_PX
                * 0.012
            )
        ),
    )

    for candidate in candidates:
        if (
            unique
            and
            abs(
                candidate[
                    "length"
                ]
                -
                unique[
                    -1
                ][
                    "length"
                ]
            )
            <= merge_tolerance
        ):
            # Prefer an offcut if two nearly identical choices exist.
            if (
                candidate[
                    "source"
                ]
                ==
                "offcut"
            ):
                unique[
                    -1
                ] = candidate

            continue

        unique.append(
            candidate
        )

    return unique


# ============================================================
# CANDIDATE SCORING
# ============================================================

def score_starter(
    candidate,
    previous_rows,
    row_index,
    rng,
):
    starter = int(
        candidate[
            "length"
        ]
    )

    score = 0.0

    # --------------------------------------------------------
    # Immediate previous row: hard stagger rule.
    # --------------------------------------------------------

    if previous_rows:
        previous = previous_rows[
            -1
        ][
            "starter_px"
        ]

        distance = circular_distance(
            starter,
            previous,
            PLANK_LENGTH_PX,
        )

        if distance < MIN_STAGGER_PX:
            return None

        score += (
            distance
            /
            PLANK_LENGTH_PX
        ) * 2.5

    # --------------------------------------------------------
    # Row N-2: softer anti-H-joint rule.
    # --------------------------------------------------------

    if len(
        previous_rows
    ) >= 2:
        previous2 = previous_rows[
            -2
        ][
            "starter_px"
        ]

        distance2 = circular_distance(
            starter,
            previous2,
            PLANK_LENGTH_PX,
        )

        if (
            distance2
            <
            SECOND_NEIGHBOR_MIN_PX
        ):
            score -= 0.8
        else:
            score += (
                distance2
                /
                PLANK_LENGTH_PX
            ) * 0.7

    # --------------------------------------------------------
    # Discourage repeating any recent phase.
    # --------------------------------------------------------

    for lookback, row in enumerate(
        reversed(
            previous_rows[
                -4:
            ]
        ),
        start=1,
    ):
        distance = circular_distance(
            starter,
            row[
                "starter_px"
            ],
            PLANK_LENGTH_PX,
        )

        if (
            distance
            <
            PLANK_LENGTH_PX
            * 0.07
        ):
            score -= (
                0.35
                /
                lookback
            )

    # --------------------------------------------------------
    # Installer prefers using a useful offcut instead of making
    # an unnecessary new cut.
    # --------------------------------------------------------

    if (
        candidate[
            "source"
        ]
        ==
        "offcut"
    ):
        score += OFFCUT_REUSE_BONUS

    # --------------------------------------------------------
    # Avoid starters too close to the minimum legal length.
    # --------------------------------------------------------

    center = (
        PLANK_LENGTH_PX
        * 0.5
    )

    center_distance = abs(
        starter - center
    )

    score += (
        1.0
        -
        center_distance
        /
        center
    ) * 0.12

    # Deterministic small tie breaker.
    score += (
        rng.random()
        * 0.02
    )

    return score


# ============================================================
# OFFCUT UPDATE
# ============================================================

def update_offcut_pool(
    offcut_pool,
    chosen_candidate,
):
    pool = list(
        offcut_pool
    )

    starter = int(
        chosen_candidate[
            "length"
        ]
    )

    # --------------------------------------------------------
    # If starter was an existing offcut, consume it.
    # --------------------------------------------------------

    if (
        chosen_candidate[
            "source"
        ]
        ==
        "offcut"
    ):
        index = chosen_candidate[
            "offcut_index"
        ]

        if (
            index is not None
            and
            0
            <= index
            < len(
                pool
            )
        ):
            pool.pop(
                index
            )

    # --------------------------------------------------------
    # If we cut a new full plank to make the starter, the other
    # side becomes a useful leftover.
    # --------------------------------------------------------

    else:
        leftover = (
            PLANK_LENGTH_PX
            -
            starter
        )

        if valid_piece_length(
            leftover
        ):
            pool.append(
                int(
                    leftover
                )
            )

    # --------------------------------------------------------
    # Remove almost-identical leftovers and tiny/invalid ones.
    # --------------------------------------------------------

    cleaned = []

    for length in sorted(
        pool,
        reverse=True,
    ):
        if not valid_piece_length(
            length
        ):
            continue

        if any(
            abs(
                length
                -
                old
            )
            <
            PLANK_LENGTH_PX
            * 0.025

            for old
            in cleaned
        ):
            continue

        cleaned.append(
            int(
                length
            )
        )

        if len(
            cleaned
        ) >= MAX_OFFCUT_POOL:
            break

    return cleaned


# ============================================================
# BUILD ONE INSTALLATION
# ============================================================

def generate_candidate_installation(
    rng,
):
    rows = []
    offcut_pool = []

    for row_index in range(
        ROW_COUNT
    ):
        candidates = build_starter_candidates(
            offcut_pool,
            rng,
        )

        scored = []

        for candidate in candidates:
            score = score_starter(
                candidate,
                rows,
                row_index,
                rng,
            )

            if score is None:
                continue

            scored.append(
                (
                    score,
                    candidate,
                )
            )

        if not scored:
            return None

        scored.sort(
            key=lambda item:
                item[
                    0
                ],
            reverse=True,
        )

        top = scored[
            :
            min(
                TOP_CANDIDATES_PER_ROW,
                len(
                    scored
                ),
            )
        ]

        # Don't always take exact maximum; installers have many
        # valid arrangements. Search attempts will keep the best
        # complete cyclic installation.
        weights = np.array(
            [
                max(
                    score,
                    0.01,
                )
                for score, _
                in top
            ],
            dtype=np.float64,
        )

        weights = (
            weights
            /
            weights.sum()
        )

        selection_index = rng.choices(
            range(
                len(
                    top
                )
            ),
            weights=
                weights.tolist(),
            k=1,
        )[
            0
        ]

        score, chosen = top[
            selection_index
        ]

        starter = int(
            chosen[
                "length"
            ]
        )

        leftover_generated = (
            PLANK_LENGTH_PX
            -
            starter
            if chosen[
                "source"
            ]
            ==
            "new_cut"
            else None
        )

        rows.append(
            {
                "row_index":
                    row_index,

                "starter_px":
                    starter,

                "source":
                    chosen[
                        "source"
                    ],

                "leftover_generated_px":
                    (
                        int(
                            leftover_generated
                        )
                        if leftover_generated
                        is not None
                        else None
                    ),

                "row_score":
                    float(
                        score
                    ),
            }
        )

        offcut_pool = update_offcut_pool(
            offcut_pool,
            chosen,
        )

    return {
        "rows":
            rows,

        "remaining_offcuts":
            offcut_pool,
    }


# ============================================================
# CYCLIC INSTALLATION SCORE
# ============================================================

def evaluate_installation(
    installation,
):
    rows = installation[
        "rows"
    ]

    if len(
        rows
    ) != ROW_COUNT:
        return None

    adjacent_distances = []
    second_distances = []

    for index in range(
        ROW_COUNT
    ):
        a = rows[
            index
        ][
            "starter_px"
        ]

        b = rows[
            (
                index + 1
            )
            % ROW_COUNT
        ][
            "starter_px"
        ]

        adjacent = circular_distance(
            a,
            b,
            PLANK_LENGTH_PX,
        )

        adjacent_distances.append(
            adjacent
        )

        c = rows[
            (
                index + 2
            )
            % ROW_COUNT
        ][
            "starter_px"
        ]

        second = circular_distance(
            a,
            c,
            PLANK_LENGTH_PX,
        )

        second_distances.append(
            second
        )

    # Must remain valid when supertile repeats vertically:
    # last row -> first row is included above.
    if min(
        adjacent_distances
    ) < MIN_STAGGER_PX:
        return None

    # A strong layout maximizes its weakest stagger.
    minimum_adjacent = min(
        adjacent_distances
    )

    average_adjacent = float(
        np.mean(
            adjacent_distances
        )
    )

    minimum_second = min(
        second_distances
    )

    reused_offcuts = sum(
        1
        for row
        in rows
        if row[
            "source"
        ]
        ==
        "offcut"
    )

    # Distinct phases reduce obvious repeated ladders.
    rounded_phases = {
        int(
            round(
                row[
                    "starter_px"
                ]
                /
                8.0
            )
        )
        for row
        in rows
    }

    diversity = (
        len(
            rounded_phases
        )
        /
        float(
            ROW_COUNT
        )
    )

    score = (
        minimum_adjacent
        * 3.5
        +
        average_adjacent
        * 1.1
        +
        minimum_second
        * 0.35
        +
        reused_offcuts
        * 18.0
        +
        diversity
        * PLANK_LENGTH_PX
        * 0.4
    )

    return {
        "score":
            float(
                score
            ),

        "minimum_adjacent_stagger_px":
            int(
                minimum_adjacent
            ),

        "average_adjacent_stagger_px":
            float(
                average_adjacent
            ),

        "minimum_second_neighbor_stagger_px":
            int(
                minimum_second
            ),

        "offcut_reuse_count":
            int(
                reused_offcuts
            ),

        "phase_diversity":
            float(
                diversity
            ),
    }


# ============================================================
# SEARCH BEST PERIODIC INSTALLATION
# ============================================================

def search_best_installation():
    best = None

    for attempt in range(
        SEARCH_ATTEMPTS
    ):
        rng = random.Random(
            RANDOM_SEED
            +
            attempt
            * 7919
        )

        installation = (
            generate_candidate_installation(
                rng
            )
        )

        if installation is None:
            continue

        evaluation = evaluate_installation(
            installation
        )

        if evaluation is None:
            continue

        if (
            best is None
            or
            evaluation[
                "score"
            ]
            >
            best[
                "evaluation"
            ][
                "score"
            ]
        ):
            best = {
                "installation":
                    installation,

                "evaluation":
                    evaluation,

                "attempt":
                    attempt,
            }

    if best is None:
        raise RuntimeError(
            "Could not build a valid periodic flooring layout.\n"
            "Try lowering MIN_STAGGER_FRACTION slightly."
        )

    return best


# ============================================================
# BUILD PERIODIC BOARD GEOMETRY
# ============================================================

def build_row_boards(
    row_index,
    starter,
):
    """
    Build boards on a CIRCLE of circumference TILE_WIDTH_PX.

    The first visible fragment [0, starter] and the final visible
    fragment at the right edge are the SAME physical board.

    This is the critical reason horizontal repetition has no
    artificial block boundary.
    """

    y0 = (
        row_index
        * PLANK_WIDTH_PX
    )

    y1 = (
        y0
        +
        PLANK_WIDTH_PX
    )

    joints = []

    x = starter

    while x < TILE_WIDTH_PX:
        joints.append(
            int(
                x
            )
        )

        x += (
            PLANK_LENGTH_PX
        )

    boundaries = (
        [0]
        +
        joints
        +
        [TILE_WIDTH_PX]
    )

    boards = []

    # --------------------------------------------------------
    # Crossing board:
    # right fragment + left fragment are one physical board.
    # --------------------------------------------------------

    if joints:
        last_joint = joints[
            -1
        ]

        crossing_fragments = [
            {
                "x0":
                    int(
                        last_joint
                    ),

                "x1":
                    int(
                        TILE_WIDTH_PX
                    ),

                "y0":
                    int(
                        y0
                    ),

                "y1":
                    int(
                        y1
                    ),
            },
            {
                "x0":
                    0,

                "x1":
                    int(
                        starter
                    ),

                "y0":
                    int(
                        y0
                    ),

                "y1":
                    int(
                        y1
                    ),
            },
        ]

        boards.append(
            {
                "row_index":
                    row_index,

                "board_local_index":
                    0,

                "crosses_horizontal_boundary":
                    True,

                "fragments":
                    crossing_fragments,

                "length_px":
                    int(
                        (
                            TILE_WIDTH_PX
                            -
                            last_joint
                        )
                        +
                        starter
                    ),
            }
        )

    # --------------------------------------------------------
    # Fully visible interior boards.
    # --------------------------------------------------------

    for index in range(
        len(
            joints
        )
        -
        1
    ):
        x0 = joints[
            index
        ]

        x1 = joints[
            index + 1
        ]

        boards.append(
            {
                "row_index":
                    row_index,

                "board_local_index":
                    len(
                        boards
                    ),

                "crosses_horizontal_boundary":
                    False,

                "fragments": [
                    {
                        "x0":
                            int(
                                x0
                            ),

                        "x1":
                            int(
                                x1
                            ),

                        "y0":
                            int(
                                y0
                            ),

                        "y1":
                            int(
                                y1
                            ),
                    }
                ],

                "length_px":
                    int(
                        x1
                        -
                        x0
                    ),
            }
        )

    return (
        boards,
        joints,
    )


def build_full_geometry(
    rows,
):
    all_boards = []
    row_geometry = []

    global_board_id = 0

    for row in rows:
        row_index = row[
            "row_index"
        ]

        starter = row[
            "starter_px"
        ]

        boards, joints = (
            build_row_boards(
                row_index,
                starter,
            )
        )

        board_ids = []

        for board in boards:
            board[
                "board_id"
            ] = global_board_id

            board_ids.append(
                global_board_id
            )

            global_board_id += 1

            all_boards.append(
                board
            )

        row_geometry.append(
            {
                "row_index":
                    row_index,

                "starter_px":
                    starter,

                "joint_positions_px":
                    joints,

                "board_ids":
                    board_ids,

                "starter_source":
                    row[
                        "source"
                    ],

                "leftover_generated_px":
                    row[
                        "leftover_generated_px"
                    ],
            }
        )

    return (
        all_boards,
        row_geometry,
    )


# ============================================================
# VISUALIZATION
# ============================================================

def board_fill_value(
    board_id,
):
    rng = random.Random(
        9000
        +
        board_id
        * 131
    )

    return rng.randint(
        175,
        232,
    )


def draw_layout(
    boards,
):
    canvas = np.full(
        (
            TILE_HEIGHT_PX,
            TILE_WIDTH_PX,
            3,
        ),
        245,
        dtype=np.uint8,
    )

    # --------------------------------------------------------
    # Fill each physical board.
    #
    # If a board crosses the left/right periodic boundary,
    # BOTH fragments get the same fill.
    # --------------------------------------------------------

    for board in boards:
        value = board_fill_value(
            board[
                "board_id"
            ]
        )

        fill = (
            value,
            value,
            value,
        )

        for fragment in board[
            "fragments"
        ]:
            x0 = fragment[
                "x0"
            ]

            x1 = fragment[
                "x1"
            ]

            y0 = fragment[
                "y0"
            ]

            y1 = fragment[
                "y1"
            ]

            cv2.rectangle(
                canvas,
                (
                    x0,
                    y0,
                ),
                (
                    x1 - 1,
                    y1 - 1,
                ),
                fill,
                -1,
            )

    # --------------------------------------------------------
    # Draw horizontal row seams.
    # These are real plank side seams, not tile boundaries.
    # --------------------------------------------------------

    for row_index in range(
        1,
        ROW_COUNT
    ):
        y = (
            row_index
            * PLANK_WIDTH_PX
        )

        cv2.line(
            canvas,
            (
                0,
                y,
            ),
            (
                TILE_WIDTH_PX - 1,
                y,
            ),
            (
                45,
                45,
                45,
            ),
            SEAM_THICKNESS,
            cv2.LINE_AA,
        )

    # --------------------------------------------------------
    # Draw only true butt joints.
    # DO NOT draw the outer left/right supertile boundary.
    # --------------------------------------------------------

    for board in boards:
        if board[
            "crosses_horizontal_boundary"
        ]:
            continue

        fragment = board[
            "fragments"
        ][
            0
        ]

        x = fragment[
            "x0"
        ]

        y0 = fragment[
            "y0"
        ]

        y1 = fragment[
            "y1"
        ]

        cv2.line(
            canvas,
            (
                x,
                y0,
            ),
            (
                x,
                y1 - 1,
            ),
            (
                45,
                45,
                45,
            ),
            SEAM_THICKNESS,
            cv2.LINE_AA,
        )

    return canvas


def make_repeat_preview(
    tile,
):
    return np.tile(
        tile,
        (
            PREVIEW_REPEAT_Y,
            PREVIEW_REPEAT_X,
            1,
        ),
    )


def make_repeat_debug(
    repeat_preview,
):
    debug = repeat_preview.copy()

    h, w = debug.shape[
        :2
    ]

    # Show where the supertile boundaries ACTUALLY are.
    # In a correct layout, these magenta lines should cut through
    # an otherwise continuous installation.
    for x in range(
        TILE_WIDTH_PX,
        w,
        TILE_WIDTH_PX,
    ):
        cv2.line(
            debug,
            (
                x,
                0,
            ),
            (
                x,
                h - 1,
            ),
            (
                255,
                0,
                255,
            ),
            2,
            cv2.LINE_AA,
        )

    for y in range(
        TILE_HEIGHT_PX,
        h,
        TILE_HEIGHT_PX,
    ):
        cv2.line(
            debug,
            (
                0,
                y,
            ),
            (
                w - 1,
                y,
            ),
            (
                255,
                0,
                255,
            ),
            2,
            cv2.LINE_AA,
        )

    return debug



# ============================================================
# MATERIAL ORIENTATION DETECTION
# ============================================================

def detect_material_orientation():
    """
    Decide whether the source material's plank LENGTH runs:

        horizontal -> left/right
        vertical   -> top/bottom

    Primary evidence:
        SAM3-confirmed piece bounding boxes.

    Secondary evidence:
        long directional image seams.

    The result is intentionally independent of any fixed number
    of planks or rows.
    """

    if ORIENTATION_MODE in {
        "horizontal",
        "vertical",
    }:
        return {
            "orientation":
                ORIENTATION_MODE,

            "confidence":
                1.0,

            "sam_signal":
                None,

            "edge_signal":
                None,

            "source":
                "manual_override",
        }

    # --------------------------------------------------------
    # SAM3 piece-shape evidence
    # --------------------------------------------------------

    sam_signal = None
    sam_weight_total = 0.0
    sam_accumulator = 0.0
    sam_piece_count = 0

    if SAM3_PIECE_LAYOUT_JSON.exists():
        try:
            with open(
                SAM3_PIECE_LAYOUT_JSON,
                "r",
                encoding="utf-8",
            ) as file:
                piece_layout = json.load(
                    file
                )

            for piece in piece_layout.get(
                "pieces",
                [],
            ):
                box = piece.get(
                    "box"
                )

                if (
                    not box
                    or
                    len(
                        box
                    ) < 4
                ):
                    continue

                x0, y0, x1, y1 = [
                    float(
                        value
                    )
                    for value
                    in box[
                        :4
                    ]
                ]

                width = max(
                    1.0,
                    x1 - x0,
                )

                height = max(
                    1.0,
                    y1 - y0,
                )

                area = (
                    width
                    * height
                )

                sam_score = float(
                    piece.get(
                        "sam_score",
                        1.0,
                    )
                )

                # log aspect ratio is symmetric:
                #
                #   > 0 -> tall -> vertical
                #   < 0 -> wide -> horizontal
                #
                # tanh limits extreme boxes from dominating.
                shape_signal = math.tanh(
                    math.log(
                        height
                        / width
                    )
                )

                # Larger/high-confidence SAM pieces matter more.
                weight = (
                    max(
                        sam_score,
                        0.05,
                    )
                    *
                    math.sqrt(
                        area
                    )
                )

                sam_accumulator += (
                    shape_signal
                    * weight
                )

                sam_weight_total += (
                    weight
                )

                sam_piece_count += 1

            if sam_weight_total > 1e-8:
                sam_signal = (
                    sam_accumulator
                    / sam_weight_total
                )

        except Exception as error:
            print(
                "WARNING: could not use SAM3 orientation metadata:",
                error,
            )

    # --------------------------------------------------------
    # Directional image-edge evidence
    # --------------------------------------------------------

    edge_signal = None

    material = cv2.imread(
        str(
            MATERIAL_IMAGE
        ),
        cv2.IMREAD_GRAYSCALE,
    )

    if material is not None:
        gray = (
            material.astype(
                np.float32
            )
            / 255.0
        )

        # Mild blur removes high-frequency grain while retaining
        # long plank separators.
        gray = cv2.GaussianBlur(
            gray,
            (
                0,
                0,
            ),
            sigmaX=1.2,
            sigmaY=1.2,
            borderType=cv2.BORDER_REFLECT,
        )

        gx = np.abs(
            cv2.Scharr(
                gray,
                cv2.CV_32F,
                1,
                0,
            )
        )

        gy = np.abs(
            cv2.Scharr(
                gray,
                cv2.CV_32F,
                0,
                1,
            )
        )

        # Vertical plank seams produce X-gradient energy.
        # Horizontal plank seams produce Y-gradient energy.
        gx_cap = np.percentile(
            gx,
            92,
        )

        gy_cap = np.percentile(
            gy,
            92,
        )

        gx_score = float(
            np.mean(
                np.minimum(
                    gx,
                    gx_cap,
                )
            )
        )

        gy_score = float(
            np.mean(
                np.minimum(
                    gy,
                    gy_cap,
                )
            )
        )

        edge_signal = (
            gx_score
            - gy_score
        ) / max(
            gx_score
            + gy_score,
            1e-8,
        )

    # --------------------------------------------------------
    # Fuse evidence
    # --------------------------------------------------------

    if (
        sam_signal is not None
        and
        edge_signal is not None
    ):
        combined = (
            0.78
            * sam_signal
            +
            0.22
            * edge_signal
        )

        source = (
            "sam3_plus_edges"
        )

    elif sam_signal is not None:
        combined = (
            sam_signal
        )

        source = (
            "sam3"
        )

    elif edge_signal is not None:
        combined = (
            edge_signal
        )

        source = (
            "image_edges"
        )

    else:
        # Safe fallback: preserve old behavior.
        combined = -1.0

        source = (
            "fallback_horizontal"
        )

    orientation = (
        "vertical"
        if combined >= 0.0
        else "horizontal"
    )

    # A rough confidence useful for logging/debugging.
    confidence = min(
        1.0,
        0.55
        +
        abs(
            combined
        )
        * 0.45,
    )

    return {
        "orientation":
            orientation,

        "confidence":
            float(
                confidence
            ),

        "combined_signal":
            float(
                combined
            ),

        "sam_signal":
            (
                float(
                    sam_signal
                )
                if sam_signal
                is not None
                else None
            ),

        "edge_signal":
            (
                float(
                    edge_signal
                )
                if edge_signal
                is not None
                else None
            ),

        "sam_piece_count":
            int(
                sam_piece_count
            ),

        "source":
            source,
    }


def orient_final_image(
    image,
    material_orientation,
):
    """
    Internal installer geometry is horizontal.

    If real material planks run vertically, rotate the complete
    periodic result as ONE image. Periodicity is preserved exactly.
    """

    if (
        material_orientation
        ==
        "vertical"
    ):
        return cv2.rotate(
            image,
            cv2.ROTATE_90_CLOCKWISE,
        )

    return image.copy()


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 86)
print("PHASE 07 - VIRTUAL FLOORING INSTALLER")
print("PERIODIC GEOMETRY ONLY - NO MATERIAL TEXTURE")
print("=" * 86)


orientation_info = detect_material_orientation()

material_orientation = (
    orientation_info[
        "orientation"
    ]
)

print()
print(
    "Detected material plank orientation:",
    material_orientation,
)

print(
    "Orientation confidence:",
    f"{orientation_info['confidence']:.3f}",
)

print(
    "Orientation source:",
    orientation_info[
        "source"
    ],
)


print()
print(
    "Plank length:",
    PLANK_LENGTH_PX,
)

print(
    "Plank width:",
    PLANK_WIDTH_PX,
)

print(
    "Supertile:",
    TILE_WIDTH_PX,
    "x",
    TILE_HEIGHT_PX,
)

print(
    "Rows:",
    ROW_COUNT,
)

print(
    "Minimum adjacent stagger:",
    MIN_STAGGER_PX,
)


# ============================================================
# SEARCH
# ============================================================

best = search_best_installation()

installation = best[
    "installation"
]

evaluation = best[
    "evaluation"
]

rows = installation[
    "rows"
]

print()
print(
    "Best search attempt:",
    best[
        "attempt"
    ],
)

print(
    "Minimum cyclic stagger:",
    evaluation[
        "minimum_adjacent_stagger_px"
    ],
)

print(
    "Average cyclic stagger:",
    f"{evaluation['average_adjacent_stagger_px']:.2f}",
)

print(
    "Offcuts reused:",
    evaluation[
        "offcut_reuse_count"
    ],
)

print(
    "Phase diversity:",
    f"{evaluation['phase_diversity']:.2f}",
)

print()

for row in rows:
    print(
        f"row {row['row_index']:02d}: "
        f"starter={row['starter_px']:4d}px "
        f"source={row['source']:7s} "
        f"leftover={row['leftover_generated_px']}"
    )


# ============================================================
# BUILD GEOMETRY
# ============================================================

boards, row_geometry = (
    build_full_geometry(
        rows
    )
)

print()
print(
    "Physical boards in one periodic supertile:",
    len(
        boards
    ),
)


# ============================================================
# SAVE TILE
# ============================================================

# Installer always creates one canonical horizontal geometry.
base_layout_image = draw_layout(
    boards
)

# Orient the entire periodic material according to the source.
layout_image = orient_final_image(
    base_layout_image,
    material_orientation,
)

layout_path = (
    OUTPUT_DIR
    / "01_flooring_layout.png"
)

cv2.imwrite(
    str(
        layout_path
    ),
    layout_image,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)


# ============================================================
# SAVE 2x2 REPEAT PREVIEW
# ============================================================
#
# Build repeat/debug in canonical coordinates FIRST, then rotate
# the whole result. This guarantees that the magenta boundaries
# remain the true periodic boundaries after orientation changes.

if SAVE_PIPELINE_DEBUG:
    base_repeat_preview = make_repeat_preview(
        base_layout_image
    )

if SAVE_PIPELINE_DEBUG:
    repeat_preview = orient_final_image(
        base_repeat_preview,
        material_orientation,
    )

preview_path = (
    OUTPUT_DIR
    / "02_repeat_preview_2x2.png"
)

if SAVE_PIPELINE_DEBUG:
    cv2.imwrite(
        str(
            preview_path
        ),
        repeat_preview,
        [
            cv2.IMWRITE_PNG_COMPRESSION,
            2,
        ],
    )


# ============================================================
# SAVE DEBUG PREVIEW WITH SUPERTILE BOUNDARIES
# ============================================================

if SAVE_PIPELINE_DEBUG:
    base_repeat_debug = make_repeat_debug(
        base_repeat_preview
    )

if SAVE_PIPELINE_DEBUG:
    repeat_debug = orient_final_image(
        base_repeat_debug,
        material_orientation,
    )

debug_path = (
    OUTPUT_DIR
    / "03_repeat_debug_boundaries.jpg"
)

if SAVE_PIPELINE_DEBUG:
    cv2.imwrite(
        str(
            debug_path
        ),
        repeat_debug,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY,
        ],
    )


# ============================================================
# FINAL OUTPUT DIMENSIONS
# ============================================================

if material_orientation == "vertical":
    FINAL_TILE_WIDTH_PX = (
        TILE_HEIGHT_PX
    )

    FINAL_TILE_HEIGHT_PX = (
        TILE_WIDTH_PX
    )

    OUTPUT_ROTATION = (
        "90_clockwise"
    )

else:
    FINAL_TILE_WIDTH_PX = (
        TILE_WIDTH_PX
    )

    FINAL_TILE_HEIGHT_PX = (
        TILE_HEIGHT_PX
    )

    OUTPUT_ROTATION = (
        "none"
    )


# ============================================================
# JSON
# ============================================================

metadata = {
    "version":
        "virtual-flooring-installer-v2-auto-orientation",

    "tile": {
        "width_px":
            int(
                FINAL_TILE_WIDTH_PX
            ),

        "height_px":
            int(
                FINAL_TILE_HEIGHT_PX
            ),

        "canonical_horizontal_width_px":
            int(
                TILE_WIDTH_PX
            ),

        "canonical_horizontal_height_px":
            int(
                TILE_HEIGHT_PX
            ),

        "material_plank_orientation":
            material_orientation,

        "output_rotation":
            OUTPUT_ROTATION,

        "row_count":
            int(
                ROW_COUNT
            ),

        "plank_length_px":
            int(
                PLANK_LENGTH_PX
            ),

        "plank_width_px":
            int(
                PLANK_WIDTH_PX
            ),
    },

    "orientation_analysis": orientation_info,

    "geometry_coordinate_system":
        "horizontal_canonical_before_output_rotation",

    "installer_rules": {
        "minimum_piece_fraction":
            float(
                MIN_PIECE_FRACTION
            ),

        "minimum_piece_px":
            int(
                MIN_PIECE_PX
            ),

        "minimum_adjacent_stagger_fraction":
            float(
                MIN_STAGGER_FRACTION
            ),

        "minimum_adjacent_stagger_px":
            int(
                MIN_STAGGER_PX
            ),

        "offcut_reuse":
            True,

        "periodic_horizontal_geometry":
            True,

        "periodic_vertical_layout":
            True,
    },

    "search": {
        "attempts":
            int(
                SEARCH_ATTEMPTS
            ),

        "winning_attempt":
            int(
                best[
                    "attempt"
                ]
            ),

        "evaluation":
            evaluation,
    },

    "remaining_offcuts_px": [
        int(
            value
        )
        for value
        in installation[
            "remaining_offcuts"
        ]
    ],

    "rows":
        row_geometry,

    "boards":
        boards,

    "outputs": {
        "layout":
            str(
                layout_path
            ),

        "repeat_preview":
            str(
                preview_path
            ),

        "repeat_debug":
            str(
                debug_path
            ),
    },
}

json_path = (
    OUTPUT_DIR
    / "flooring_layout.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        metadata,
        file,
        indent=2,
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 86)
print("LAYOUT COMPLETE")
print("=" * 86)

print()
print(
    "1. One periodic layout:"
)
print(
    layout_path
)

print()
print(
    "2. 2x2 repeat preview:"
)
print(
    preview_path
)

print()
print(
    "3. Repeat preview with actual supertile boundaries:"
)
print(
    debug_path
)

print()
print(
    "4. Geometry metadata:"
)
print(
    json_path
)

print()
print(
    "IMPORTANT:"
)
print(
    "The left/right edge is NOT a flooring joint."
)
print(
    "Boards crossing that edge are represented as one physical board."
)


print()
print(
    "Final plank orientation:",
    material_orientation,
)

print(
    "Output rotation:",
    OUTPUT_ROTATION,
)

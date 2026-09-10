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

MATERIAL_IMAGE = Path(
    os.environ.get(
        "MATERIAL_IMAGE",
        ROOT / "data" / "materials" / "floor_material7.jpeg",
    )
)

SAM3_PIECE_LAYOUT_JSON = (
    ROOT
    / "output"
    / "06d_sam3_primary_pieces"
    / "piece_layout.json"
)

FLOORING_LAYOUT_JSON = (
    ROOT
    / "output"
    / "07_flooring_layout_v2"
    / "flooring_layout.json"
)

OUTPUT_DIR = (
    ROOT
    / "output"
    / "08_sam3_textured_flooring_v2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# PURPOSE
# ============================================================
#
# Input:
#   1. real single-plank appearances from SAM3
#   2. periodic installer geometry from Phase 07
#
# Output:
#   a periodic textured flooring tile where:
#
#   - the board layout follows installer logic
#   - each virtual board gets a real SAM3 source plank texture
#   - horizontal-boundary crossing boards stay continuous
#   - source plank direction (horizontal / vertical) is preserved
#
# Important:
#   the mapping is done in the SAME canonical coordinate system
#   used by the layout engine, then the whole finished tile is
#   rotated if the source material is vertical.
# ============================================================


# ============================================================
# SOURCE CROP
# ============================================================

# Keep very small inset so source plank edges still contribute
# natural seam/bevel appearance.
CROP_INSET_PX = 1


# ============================================================
# TEXTURE ASSIGNMENT SEARCH
# ============================================================

SEARCH_ATTEMPTS = 650
RANDOM_SEED = 20260825

TOP_K_GREEDY = 4

# Penalties / rewards.
PENALTY_SAME_HORIZONTAL_NEIGHBOR = 4.5
PENALTY_SAME_HORIZONTAL_SOURCE_COLUMN = 1.0

PENALTY_SAME_VERTICAL_OVERLAP = 6.0
PENALTY_SAME_VERTICAL_SOURCE_COLUMN = 1.1

PENALTY_USAGE_REPEAT = 0.22

REWARD_HIGH_SAM_SCORE = 0.30
REWARD_DIVERSITY = 0.55

# discourage too-regular row patterns
PENALTY_REPEAT_SAME_INDEX_IN_NEXT_ROW = 0.85


# ============================================================
# PREVIEW
# ============================================================

PREVIEW_REPEAT_X = 2
PREVIEW_REPEAT_Y = 2

JPEG_QUALITY = 97


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(
            file
        )


def overlap_1d(
    a0,
    a1,
    b0,
    b1,
):
    return max(
        0,
        min(
            a1,
            b1,
        )
        -
        max(
            a0,
            b0,
        ),
    )


def orient_image(
    image,
    rotation,
):
    if rotation == "90_clockwise":
        return cv2.rotate(
            image,
            cv2.ROTATE_90_CLOCKWISE,
        )

    return image.copy()


def deterministic_color(seed_value):
    rng = random.Random(
        seed_value
    )

    return (
        rng.randint(
            60,
            235,
        ),
        rng.randint(
            60,
            235,
        ),
        rng.randint(
            60,
            235,
        ),
    )


# ============================================================
# LOAD PHASE 07 LAYOUT
# ============================================================

def load_flooring_layout():
    if not FLOORING_LAYOUT_JSON.exists():
        raise RuntimeError(
            "Missing flooring layout:\n"
            f"{FLOORING_LAYOUT_JSON}\n\n"
            "Run scripts/flooring/07_flooring_layout_engine_v2.py first."
        )

    layout = load_json(
        FLOORING_LAYOUT_JSON
    )

    tile_info = layout[
        "tile"
    ]

    canonical_width = int(
        tile_info.get(
            "canonical_horizontal_width_px",
            tile_info[
                "width_px"
            ],
        )
    )

    canonical_height = int(
        tile_info.get(
            "canonical_horizontal_height_px",
            tile_info[
                "height_px"
            ],
        )
    )

    output_rotation = tile_info.get(
        "output_rotation",
        "none",
    )

    material_orientation = tile_info.get(
        "material_plank_orientation",
        "horizontal",
    )

    boards = layout[
        "boards"
    ]

    rows = layout[
        "rows"
    ]

    installation = layout.get(
        "installation",
        {},
    )

    installation_type = str(
        installation.get(
            "type",
            "straight",
        )
    ).lower()

    installation_mode = str(
        installation.get(
            "mode",
            tile_info.get(
                "installation_mode",
                "horizontal",
            ),
        )
    ).lower()

    installation_angle_deg = float(
        installation.get(
            "angle_deg",
            tile_info.get(
                "installation_angle_deg",
                0.0,
            ),
        )
    )

    return {
        "layout":
            layout,

        "canonical_width":
            canonical_width,

        "canonical_height":
            canonical_height,

        "output_rotation":
            output_rotation,

        "material_orientation":
            material_orientation,

        "boards":
            boards,

        "rows":
            rows,

        "installation_type":
            installation_type,

        "installation_mode":
            installation_mode,

        "installation_angle_deg":
            installation_angle_deg,
    }


# ============================================================
# LOAD REAL SAM3 PLANK PIECES
# ============================================================

def load_piece_library(
    material_orientation,
):
    if not SAM3_PIECE_LAYOUT_JSON.exists():
        raise RuntimeError(
            "Missing SAM3 piece layout:\n"
            f"{SAM3_PIECE_LAYOUT_JSON}\n\n"
            "Run scripts/06d_sam3_primary_piece_extractor.py first."
        )

    source = cv2.imread(
        str(
            MATERIAL_IMAGE
        ),
        cv2.IMREAD_COLOR,
    )

    if source is None:
        raise RuntimeError(
            f"Could not load source material:\n"
            f"{MATERIAL_IMAGE}"
        )

    piece_layout = load_json(
        SAM3_PIECE_LAYOUT_JSON
    )

    library = {}

    for piece in piece_layout.get(
        "pieces",
        [],
    ):
        piece_id = int(
            piece[
                "piece_id"
            ]
        )

        x0, y0, x1, y1 = [
            int(
                value
            )
            for value
            in piece[
                "box"
            ]
        ]

        inset = int(
            CROP_INSET_PX
        )

        cx0 = min(
            x1 - 1,
            x0 + inset,
        )

        cx1 = max(
            cx0 + 1,
            x1 - inset,
        )

        cy0 = min(
            y1 - 1,
            y0 + inset,
        )

        cy1 = max(
            cy0 + 1,
            y1 - inset,
        )

        crop = source[
            cy0:
            cy1,
            cx0:
            cx1,
        ].copy()

        if (
            crop.shape[0] < 8
            or
            crop.shape[1] < 8
        ):
            continue

        # ----------------------------------------------------
        # Canonical mapping space is HORIZONTAL.
        #
        # If the source material planks are vertical, rotate each
        # real source plank into horizontal canonical space.
        # ----------------------------------------------------
        if material_orientation == "vertical":
            crop = cv2.rotate(
                crop,
                cv2.ROTATE_90_CLOCKWISE,
            )

        library[
            piece_id
        ] = {
            "piece_id":
                piece_id,

            "sam_score":
                float(
                    piece.get(
                        "sam_score",
                        0.0,
                    )
                ),

            "source_column_index":
                int(
                    piece.get(
                        "column_index",
                        -1,
                    )
                ),

            "image":
                crop,

            "width_px":
                int(
                    crop.shape[1]
                ),

            "height_px":
                int(
                    crop.shape[0]
                ),
        }

    if not library:
        raise RuntimeError(
            "No valid SAM3 plank pieces were loaded."
        )

    return library


# ============================================================
# BOARD GEOMETRY HELPERS
# ============================================================

def board_visible_intervals(
    board,
):
    intervals = []

    for fragment in board[
        "fragments"
    ]:
        intervals.append(
            (
                int(
                    fragment[
                        "x0"
                    ]
                ),
                int(
                    fragment[
                        "x1"
                    ]
                ),
            )
        )

    return intervals


def board_overlap_ratio(
    board_a,
    board_b,
    reference_length,
):
    overlap = 0

    for ax0, ax1 in board_visible_intervals(
        board_a
    ):
        for bx0, bx1 in board_visible_intervals(
            board_b
        ):
            overlap += overlap_1d(
                ax0,
                ax1,
                bx0,
                bx1,
            )

    return (
        overlap
        / float(
            max(
                1,
                reference_length,
            )
        )
    )


def build_board_index(
    rows,
    boards,
):
    board_by_id = {
        int(
            board[
                "board_id"
            ]
        ): board
        for board
        in boards
    }

    row_sequences = []

    for row in rows:
        row_sequences.append(
            {
                "row_index":
                    int(
                        row[
                            "row_index"
                        ]
                    ),

                "starter_px":
                    int(
                        row[
                            "starter_px"
                        ]
                    ),

                "board_ids":
                    [
                        int(
                            board_id
                        )
                        for board_id
                        in row[
                            "board_ids"
                        ]
                    ],
            }
        )

    return (
        board_by_id,
        row_sequences,
    )


def build_vertical_overlap_graph(
    row_sequences,
    board_by_id,
    reference_length,
):
    """
    For adjacent row pairs (including last->first),
    record visible horizontal overlap between every board pair.
    """

    graph = {}

    row_count = len(
        row_sequences
    )

    for row_index in range(
        row_count
    ):
        current = row_sequences[
            row_index
        ]

        below = row_sequences[
            (
                row_index + 1
            )
            % row_count
        ]

        for board_id_a in current[
            "board_ids"
        ]:
            for board_id_b in below[
                "board_ids"
            ]:
                overlap_ratio = board_overlap_ratio(
                    board_by_id[
                        board_id_a
                    ],
                    board_by_id[
                        board_id_b
                    ],
                    reference_length,
                )

                if overlap_ratio <= 0.0:
                    continue

                graph[
                    (
                        board_id_a,
                        board_id_b,
                    )
                ] = float(
                    overlap_ratio
                )

    return graph


# ============================================================
# NORMALIZE REAL PIECE -> VIRTUAL BOARD
# ============================================================

def resize_piece_for_board(
    piece_image,
    board_length,
    board_width,
):
    interpolation = (
        cv2.INTER_AREA
        if (
            board_length
            < piece_image.shape[1]
            or
            board_width
            < piece_image.shape[0]
        )
        else cv2.INTER_CUBIC
    )

    return cv2.resize(
        piece_image,
        (
            int(
                board_length
            ),
            int(
                board_width
            ),
        ),
        interpolation=interpolation,
    )


def build_piece_render_cache(
    piece_library,
    board_by_id,
):
    """
    Cache rendered plank textures for every (piece_id, board_len, board_w).
    """

    cache = {}

    lengths = sorted(
        {
            int(
                board[
                    "length_px"
                ]
            )
            for board
            in board_by_id.values()
        }
    )

    widths = sorted(
        {
            int(
                board[
                    "fragments"
                ][0][
                    "y1"
                ]
                -
                board[
                    "fragments"
                ][0][
                    "y0"
                ]
            )
            for board
            in board_by_id.values()
        }
    )

    for piece_id, piece in piece_library.items():
        for board_length in lengths:
            for board_width in widths:
                cache[
                    (
                        piece_id,
                        board_length,
                        board_width,
                    )
                ] = resize_piece_for_board(
                    piece[
                        "image"
                    ],
                    board_length,
                    board_width,
                )

    return cache


# ============================================================
# TEXTURE ASSIGNMENT SEARCH
# ============================================================

def greedy_candidate_score(
    piece_id,
    piece_library,
    usage_count,
    row_assignments,
    row_position,
    board_id,
    board_by_id,
    previous_row_assignment,
    previous_row_board_ids,
    vertical_overlap_graph,
):
    piece = piece_library[
        piece_id
    ]

    score = 0.0

    # --------------------------------------------------------
    # Avoid repeating same source piece in a row.
    # --------------------------------------------------------

    if row_position > 0:
        left_piece_id = row_assignments[
            row_position - 1
        ]

        left_piece = piece_library[
            left_piece_id
        ]

        if piece_id == left_piece_id:
            score -= PENALTY_SAME_HORIZONTAL_NEIGHBOR

        if (
            piece[
                "source_column_index"
            ]
            ==
            left_piece[
                "source_column_index"
            ]
        ):
            score -= PENALTY_SAME_HORIZONTAL_SOURCE_COLUMN

    # --------------------------------------------------------
    # Penalize frequent reuse.
    # --------------------------------------------------------

    score -= (
        usage_count.get(
            piece_id,
            0,
        )
        * PENALTY_USAGE_REPEAT
    )

    # --------------------------------------------------------
    # Prefer stronger / cleaner SAM3 pieces a little.
    # --------------------------------------------------------

    score += (
        piece[
            "sam_score"
        ]
        * REWARD_HIGH_SAM_SCORE
    )

    # --------------------------------------------------------
    # Against vertically overlapping boards in previous row.
    # --------------------------------------------------------

    if (
        previous_row_assignment is not None
        and
        previous_row_board_ids is not None
    ):
        for prev_pos, prev_board_id in enumerate(
            previous_row_board_ids
        ):
            overlap_ratio = vertical_overlap_graph.get(
                (
                    prev_board_id,
                    board_id,
                ),
                0.0,
            )

            if overlap_ratio <= 0.0:
                continue

            prev_piece_id = previous_row_assignment[
                prev_pos
            ]

            prev_piece = piece_library[
                prev_piece_id
            ]

            if piece_id == prev_piece_id:
                score -= (
                    PENALTY_SAME_VERTICAL_OVERLAP
                    * overlap_ratio
                )

            if (
                piece[
                    "source_column_index"
                ]
                ==
                prev_piece[
                    "source_column_index"
                ]
            ):
                score -= (
                    PENALTY_SAME_VERTICAL_SOURCE_COLUMN
                    * overlap_ratio
                )

            # discourage identical position reuse row-to-row
            if row_position == prev_pos:
                if piece_id == prev_piece_id:
                    score -= (
                        PENALTY_REPEAT_SAME_INDEX_IN_NEXT_ROW
                        * overlap_ratio
                    )

    # small randomness for search exploration
    score += random.random() * 0.04

    return score


def generate_assignment_attempt(
    piece_library,
    row_sequences,
    board_by_id,
    vertical_overlap_graph,
):
    piece_ids = list(
        piece_library.keys()
    )

    usage_count = {
        piece_id: 0
        for piece_id
        in piece_ids
    }

    assignment_by_board = {}
    assignment_by_row = []

    previous_row_assignment = None
    previous_row_board_ids = None

    for row in row_sequences:
        row_board_ids = row[
            "board_ids"
        ]

        row_assignment = []

        local_candidates = piece_ids[:]

        for row_position, board_id in enumerate(
            row_board_ids
        ):
            scored = []

            for piece_id in local_candidates:
                score = greedy_candidate_score(
                    piece_id=
                        piece_id,

                    piece_library=
                        piece_library,

                    usage_count=
                        usage_count,

                    row_assignments=
                        row_assignment,

                    row_position=
                        row_position,

                    board_id=
                        board_id,

                    board_by_id=
                        board_by_id,

                    previous_row_assignment=
                        previous_row_assignment,

                    previous_row_board_ids=
                        previous_row_board_ids,

                    vertical_overlap_graph=
                        vertical_overlap_graph,
                )

                scored.append(
                    (
                        score,
                        piece_id,
                    )
                )

            scored.sort(
                key=lambda item:
                    item[0],
                reverse=True,
            )

            top = scored[
                :
                min(
                    TOP_K_GREEDY,
                    len(
                        scored
                    ),
                )
            ]

            weights = np.array(
                [
                    max(
                        score - top[-1][0] + 0.2,
                        0.05,
                    )
                    for score, _
                    in top
                ],
                dtype=np.float64,
            )

            weights /= weights.sum()

            chosen_index = random.choices(
                population=
                    list(
                        range(
                            len(
                                top
                            )
                        )
                    ),
                weights=
                    weights.tolist(),
                k=1,
            )[0]

            _, chosen_piece_id = top[
                chosen_index
            ]

            row_assignment.append(
                chosen_piece_id
            )

            assignment_by_board[
                board_id
            ] = chosen_piece_id

            usage_count[
                chosen_piece_id
            ] += 1

        assignment_by_row.append(
            row_assignment
        )

        previous_row_assignment = list(
            row_assignment
        )

        previous_row_board_ids = list(
            row_board_ids
        )

    return (
        assignment_by_board,
        assignment_by_row,
        usage_count,
    )


def evaluate_full_assignment(
    assignment_by_board,
    assignment_by_row,
    usage_count,
    piece_library,
    row_sequences,
    vertical_overlap_graph,
):
    score = 0.0

    # --------------------------------------------------------
    # Horizontal cyclic adjacency inside each row.
    # --------------------------------------------------------
    for row_index, row in enumerate(
        row_sequences
    ):
        board_ids = row[
            "board_ids"
        ]

        row_assignment = assignment_by_row[
            row_index
        ]

        n = len(
            board_ids
        )

        for position in range(
            n
        ):
            current_piece_id = row_assignment[
                position
            ]

            next_piece_id = row_assignment[
                (
                    position + 1
                )
                % n
            ]

            current_piece = piece_library[
                current_piece_id
            ]

            next_piece = piece_library[
                next_piece_id
            ]

            if current_piece_id == next_piece_id:
                score -= PENALTY_SAME_HORIZONTAL_NEIGHBOR

            if (
                current_piece[
                    "source_column_index"
                ]
                ==
                next_piece[
                    "source_column_index"
                ]
            ):
                score -= PENALTY_SAME_HORIZONTAL_SOURCE_COLUMN

    # --------------------------------------------------------
    # Vertical cyclic adjacency between neighboring rows.
    # --------------------------------------------------------
    row_count = len(
        row_sequences
    )

    for row_index in range(
        row_count
    ):
        current = row_sequences[
            row_index
        ]

        below = row_sequences[
            (
                row_index + 1
            )
            % row_count
        ]

        current_assignment = assignment_by_row[
            row_index
        ]

        below_assignment = assignment_by_row[
            (
                row_index + 1
            )
            % row_count
        ]

        for pos_a, board_id_a in enumerate(
            current[
                "board_ids"
            ]
        ):
            piece_id_a = current_assignment[
                pos_a
            ]

            piece_a = piece_library[
                piece_id_a
            ]

            for pos_b, board_id_b in enumerate(
                below[
                    "board_ids"
                ]
            ):
                overlap_ratio = vertical_overlap_graph.get(
                    (
                        board_id_a,
                        board_id_b,
                    ),
                    0.0,
                )

                if overlap_ratio <= 0.0:
                    continue

                piece_id_b = below_assignment[
                    pos_b
                ]

                piece_b = piece_library[
                    piece_id_b
                ]

                if piece_id_a == piece_id_b:
                    score -= (
                        PENALTY_SAME_VERTICAL_OVERLAP
                        * overlap_ratio
                    )

                if (
                    piece_a[
                        "source_column_index"
                    ]
                    ==
                    piece_b[
                        "source_column_index"
                    ]
                ):
                    score -= (
                        PENALTY_SAME_VERTICAL_SOURCE_COLUMN
                        * overlap_ratio
                    )

                if pos_a == pos_b:
                    if piece_id_a == piece_id_b:
                        score -= (
                            PENALTY_REPEAT_SAME_INDEX_IN_NEXT_ROW
                            * overlap_ratio
                        )

    # --------------------------------------------------------
    # Diversity reward / balance.
    # --------------------------------------------------------
    used_piece_ids = [
        piece_id
        for piece_id, count
        in usage_count.items()
        if count > 0
    ]

    score += (
        len(
            used_piece_ids
        )
        * REWARD_DIVERSITY
    )

    counts = np.array(
        list(
            usage_count.values()
        ),
        dtype=np.float32,
    )

    if len(
        counts
    ) > 0:
        score -= (
            float(
                np.std(
                    counts
                )
            )
            * 0.35
        )

    return float(
        score
    )


def search_best_assignment(
    piece_library,
    row_sequences,
    board_by_id,
    vertical_overlap_graph,
):
    best = None

    for attempt in range(
        SEARCH_ATTEMPTS
    ):
        random.seed(
            RANDOM_SEED
            +
            attempt * 31337
        )

        assignment_by_board, assignment_by_row, usage_count = (
            generate_assignment_attempt(
                piece_library=
                    piece_library,

                row_sequences=
                    row_sequences,

                board_by_id=
                    board_by_id,

                vertical_overlap_graph=
                    vertical_overlap_graph,
            )
        )

        score = evaluate_full_assignment(
            assignment_by_board=
                assignment_by_board,

            assignment_by_row=
                assignment_by_row,

            usage_count=
                usage_count,

            piece_library=
                piece_library,

            row_sequences=
                row_sequences,

            vertical_overlap_graph=
                vertical_overlap_graph,
        )

        if (
            best is None
            or
            score > best[
                "score"
            ]
        ):
            best = {
                "score":
                    score,

                "assignment_by_board":
                    assignment_by_board,

                "assignment_by_row":
                    assignment_by_row,

                "usage_count":
                    usage_count,

                "attempt":
                    attempt,
            }

    if best is None:
        raise RuntimeError(
            "Texture assignment search failed."
        )

    return best


# ============================================================
# RENDER TEXTURED CANONICAL TILE
# ============================================================

def render_textured_tile(
    canonical_width,
    canonical_height,
    boards,
    assignment_by_board,
    render_cache,
):
    canvas = np.zeros(
        (
            canonical_height,
            canonical_width,
            3,
        ),
        dtype=np.uint8,
    )

    for board in boards:
        board_id = int(
            board[
                "board_id"
            ]
        )

        piece_id = int(
            assignment_by_board[
                board_id
            ]
        )

        board_length = int(
            board[
                "length_px"
            ]
        )

        board_width = int(
            board[
                "fragments"
            ][0][
                "y1"
            ]
            -
            board[
                "fragments"
            ][0][
                "y0"
            ]
        )

        texture = render_cache[
            (
                piece_id,
                board_length,
                board_width,
            )
        ]

        # For a board crossing the periodic left/right boundary,
        # the FRAGMENTS are placed in physical order:
        #   right-edge fragment first, then left-edge fragment.
        #
        # Therefore the board texture remains continuous across
        # horizontal repetition.
        x_cursor = 0

        for fragment in board[
            "fragments"
        ]:
            x0 = int(
                fragment[
                    "x0"
                ]
            )

            x1 = int(
                fragment[
                    "x1"
                ]
            )

            y0 = int(
                fragment[
                    "y0"
                ]
            )

            y1 = int(
                fragment[
                    "y1"
                ]
            )

            fragment_width = x1 - x0

            fragment_texture = texture[
                :,
                x_cursor:
                x_cursor + fragment_width,
            ]

            canvas[
                y0:y1,
                x0:x1,
            ] = fragment_texture

            x_cursor += (
                fragment_width
            )

    return canvas


# ============================================================
# DEBUG IMAGES
# ============================================================

def draw_assignment_debug(
    canonical_tile,
    row_sequences,
    boards,
    assignment_by_board,
    piece_library,
):
    debug = canonical_tile.copy()

    board_by_id = {
        int(
            board[
                "board_id"
            ]
        ): board
        for board
        in boards
    }

    # outlines + ids
    for board in boards:
        board_id = int(
            board[
                "board_id"
            ]
        )

        piece_id = int(
            assignment_by_board[
                board_id
            ]
        )

        seed_value = (
            10000
            + piece_id * 97
        )

        color = deterministic_color(
            seed_value
        )

        for fragment in board[
            "fragments"
        ]:
            x0 = int(
                fragment[
                    "x0"
                ]
            )

            x1 = int(
                fragment[
                    "x1"
                ]
            )

            y0 = int(
                fragment[
                    "y0"
                ]
            )

            y1 = int(
                fragment[
                    "y1"
                ]
            )

            cv2.rectangle(
                debug,
                (
                    x0,
                    y0,
                ),
                (
                    x1 - 1,
                    y1 - 1,
                ),
                color,
                2,
            )

        # label near first fragment center
        first = board[
            "fragments"
        ][0]

        fx0 = int(
            first[
                "x0"
            ]
        )

        fx1 = int(
            first[
                "x1"
            ]
        )

        fy0 = int(
            first[
                "y0"
            ]
        )

        fy1 = int(
            first[
                "y1"
            ]
        )

        cx = int(
            (fx0 + fx1) * 0.5
        )

        cy = int(
            (fy0 + fy1) * 0.5
        )

        source_column = piece_library[
            piece_id
        ][
            "source_column_index"
        ]

        cv2.putText(
            debug,
            f"B{board_id}/P{piece_id}/C{source_column}",
            (
                max(
                    0,
                    cx - 58,
                ),
                cy,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            2,
            cv2.LINE_AA,
        )

    return debug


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
    canonical_tile_width,
    canonical_tile_height,
):
    debug = repeat_preview.copy()

    h, w = debug.shape[
        :2
    ]

    for x in range(
        canonical_tile_width,
        w,
        canonical_tile_width,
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
        canonical_tile_height,
        h,
        canonical_tile_height,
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
# HERRINGBONE SUPPORT
# ============================================================
#
# Straight layouts continue through the ORIGINAL Phase-08 path.
#
# Herringbone uses:
#
#   - the same SAM3 source-plank library
#   - the same canonical horizontal source normalization
#   - a periodic board-neighbor graph
#   - balanced texture assignment
#   - orientation-aware physical-board rendering
#
# A horizontal herringbone board receives a horizontal source
# plank texture.
#
# A vertical herringbone board receives the SAME canonical source
# plank texture rotated 90 degrees.
#
# Wrapped board fragments receive sequential portions of ONE
# resized source plank so texture continuity survives both
# horizontal and vertical periodic boundaries.
# ============================================================


HERRINGBONE_NEIGHBOR_SAME_PIECE_PENALTY = 6.5
HERRINGBONE_NEIGHBOR_SAME_COLUMN_PENALTY = 1.25
HERRINGBONE_USAGE_REPEAT_PENALTY = 0.24
HERRINGBONE_DIVERSITY_REWARD = 0.60
HERRINGBONE_USAGE_BALANCE_PENALTY = 0.42


def build_generic_board_index(
    boards,
):
    return {
        int(
            board[
                "board_id"
            ]
        ):
            board

        for board
        in boards
    }


def rasterize_periodic_board_ids(
    canonical_width,
    canonical_height,
    boards,
):
    """
    Rasterize physical board ids for the canonical herringbone tile.

    Because Phase 07 V4 builds exact grid coverage, every pixel
    should belong to exactly one physical board.
    """

    board_map = np.full(
        (
            canonical_height,
            canonical_width,
        ),
        -1,
        dtype=np.int32,
    )

    for board in boards:
        board_id = int(
            board[
                "board_id"
            ]
        )

        for fragment in board[
            "fragments"
        ]:
            x0 = int(
                fragment[
                    "x0"
                ]
            )

            x1 = int(
                fragment[
                    "x1"
                ]
            )

            y0 = int(
                fragment[
                    "y0"
                ]
            )

            y1 = int(
                fragment[
                    "y1"
                ]
            )

            if (
                x0 < 0
                or y0 < 0
                or x1 > canonical_width
                or y1 > canonical_height
                or x1 <= x0
                or y1 <= y0
            ):
                raise RuntimeError(
                    "Invalid herringbone board fragment: "
                    f"board={board_id}, fragment={fragment}"
                )

            existing = board_map[
                y0:y1,
                x0:x1,
            ]

            conflict = (
                existing >= 0
            ) & (
                existing != board_id
            )

            if np.any(
                conflict
            ):
                raise RuntimeError(
                    "Herringbone geometry contains overlapping "
                    f"physical boards near board {board_id}."
                )

            board_map[
                y0:y1,
                x0:x1,
            ] = board_id

    uncovered = int(
        np.sum(
            board_map < 0
        )
    )

    if uncovered > 0:
        raise RuntimeError(
            "Herringbone geometry does not fully cover its "
            f"periodic tile. Uncovered pixels: {uncovered}"
        )

    return board_map


def build_periodic_neighbor_graph(
    board_map,
):
    """
    Detect physical board adjacency directly from the canonical
    periodic tile.

    np.roll makes left/right and top/bottom adjacency periodic,
    so the graph also respects supertile boundaries.
    """

    neighbor_sets = {}

    board_ids = np.unique(
        board_map
    )

    for board_id in board_ids:
        board_id = int(
            board_id
        )

        if board_id >= 0:
            neighbor_sets[
                board_id
            ] = set()

    pair_touch_count = {}

    for axis in [
        0,
        1,
    ]:
        shifted = np.roll(
            board_map,
            shift=-1,
            axis=axis,
        )

        different = (
            board_map
            != shifted
        )

        a = board_map[
            different
        ].astype(
            np.int64
        )

        b = shifted[
            different
        ].astype(
            np.int64
        )

        valid = (
            (a >= 0)
            & (b >= 0)
            & (a != b)
        )

        a = a[
            valid
        ]

        b = b[
            valid
        ]

        for left, right in zip(
            a.tolist(),
            b.tolist(),
        ):
            left = int(
                left
            )

            right = int(
                right
            )

            lo = min(
                left,
                right,
            )

            hi = max(
                left,
                right,
            )

            pair = (
                lo,
                hi,
            )

            pair_touch_count[
                pair
            ] = (
                pair_touch_count.get(
                    pair,
                    0,
                )
                + 1
            )

    for (
        board_a,
        board_b
    ), touch_count in pair_touch_count.items():
        if touch_count <= 0:
            continue

        neighbor_sets[
            board_a
        ].add(
            board_b
        )

        neighbor_sets[
            board_b
        ].add(
            board_a
        )

    return (
        neighbor_sets,
        pair_touch_count,
    )


def herringbone_candidate_score(
    piece_id,
    board_id,
    assignment_by_board,
    usage_count,
    piece_library,
    neighbor_sets,
):
    piece = piece_library[
        piece_id
    ]

    score = 0.0

    # Prefer stronger SAM3 source pieces slightly.
    score += (
        piece[
            "sam_score"
        ]
        * REWARD_HIGH_SAM_SCORE
    )

    # Balance source usage.
    score -= (
        usage_count.get(
            piece_id,
            0,
        )
        * HERRINGBONE_USAGE_REPEAT_PENALTY
    )

    # Avoid identical / same-column source appearances on
    # physically touching herringbone boards.
    for neighbor_id in neighbor_sets.get(
        board_id,
        set(),
    ):
        if neighbor_id not in assignment_by_board:
            continue

        neighbor_piece_id = int(
            assignment_by_board[
                neighbor_id
            ]
        )

        neighbor_piece = piece_library[
            neighbor_piece_id
        ]

        if piece_id == neighbor_piece_id:
            score -= (
                HERRINGBONE_NEIGHBOR_SAME_PIECE_PENALTY
            )

        if (
            piece[
                "source_column_index"
            ]
            ==
            neighbor_piece[
                "source_column_index"
            ]
        ):
            score -= (
                HERRINGBONE_NEIGHBOR_SAME_COLUMN_PENALTY
            )

    # Search exploration.
    score += (
        random.random()
        * 0.04
    )

    return float(
        score
    )


def generate_herringbone_assignment_attempt(
    piece_library,
    board_by_id,
    neighbor_sets,
):
    piece_ids = list(
        piece_library.keys()
    )

    usage_count = {
        piece_id: 0
        for piece_id
        in piece_ids
    }

    assignment_by_board = {}

    # High-degree boards first gives the greedy solver more useful
    # constraints early.
    board_order = sorted(
        board_by_id.keys(),
        key=lambda board_id:
            (
                len(
                    neighbor_sets.get(
                        board_id,
                        set(),
                    )
                ),
                -board_id,
            ),
        reverse=True,
    )

    for board_id in board_order:
        scored = []

        for piece_id in piece_ids:
            score = herringbone_candidate_score(
                piece_id=
                    piece_id,

                board_id=
                    board_id,

                assignment_by_board=
                    assignment_by_board,

                usage_count=
                    usage_count,

                piece_library=
                    piece_library,

                neighbor_sets=
                    neighbor_sets,
            )

            scored.append(
                (
                    score,
                    piece_id,
                )
            )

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
                TOP_K_GREEDY,
                len(
                    scored
                ),
            )
        ]

        weights = np.array(
            [
                max(
                    score
                    - top[
                        -1
                    ][
                        0
                    ]
                    + 0.20,
                    0.05,
                )
                for score, _
                in top
            ],
            dtype=np.float64,
        )

        weights /= weights.sum()

        chosen_index = random.choices(
            population=
                list(
                    range(
                        len(
                            top
                        )
                    )
                ),

            weights=
                weights.tolist(),

            k=1,
        )[
            0
        ]

        _, chosen_piece_id = top[
            chosen_index
        ]

        assignment_by_board[
            board_id
        ] = int(
            chosen_piece_id
        )

        usage_count[
            chosen_piece_id
        ] += 1

    return (
        assignment_by_board,
        usage_count,
    )


def evaluate_herringbone_assignment(
    assignment_by_board,
    usage_count,
    piece_library,
    neighbor_sets,
):
    score = 0.0

    visited_pairs = set()

    for board_id, neighbors in neighbor_sets.items():
        piece_id = int(
            assignment_by_board[
                board_id
            ]
        )

        piece = piece_library[
            piece_id
        ]

        for neighbor_id in neighbors:
            pair = tuple(
                sorted(
                    (
                        int(
                            board_id
                        ),
                        int(
                            neighbor_id
                        ),
                    )
                )
            )

            if pair in visited_pairs:
                continue

            visited_pairs.add(
                pair
            )

            neighbor_piece_id = int(
                assignment_by_board[
                    neighbor_id
                ]
            )

            neighbor_piece = piece_library[
                neighbor_piece_id
            ]

            if piece_id == neighbor_piece_id:
                score -= (
                    HERRINGBONE_NEIGHBOR_SAME_PIECE_PENALTY
                )

            if (
                piece[
                    "source_column_index"
                ]
                ==
                neighbor_piece[
                    "source_column_index"
                ]
            ):
                score -= (
                    HERRINGBONE_NEIGHBOR_SAME_COLUMN_PENALTY
                )

    used_piece_ids = [
        piece_id
        for piece_id, count
        in usage_count.items()
        if count > 0
    ]

    score += (
        len(
            used_piece_ids
        )
        * HERRINGBONE_DIVERSITY_REWARD
    )

    counts = np.array(
        list(
            usage_count.values()
        ),
        dtype=np.float32,
    )

    if len(
        counts
    ) > 0:
        score -= (
            float(
                np.std(
                    counts
                )
            )
            * HERRINGBONE_USAGE_BALANCE_PENALTY
        )

    # High-score source pieces get a small global reward.
    for board_id, piece_id in assignment_by_board.items():
        score += (
            piece_library[
                piece_id
            ][
                "sam_score"
            ]
            * 0.025
        )

    return float(
        score
    )


def search_best_herringbone_assignment(
    piece_library,
    board_by_id,
    neighbor_sets,
):
    best = None

    for attempt in range(
        SEARCH_ATTEMPTS
    ):
        random.seed(
            RANDOM_SEED
            +
            attempt
            * 31337
        )

        assignment_by_board, usage_count = (
            generate_herringbone_assignment_attempt(
                piece_library=
                    piece_library,

                board_by_id=
                    board_by_id,

                neighbor_sets=
                    neighbor_sets,
            )
        )

        score = evaluate_herringbone_assignment(
            assignment_by_board=
                assignment_by_board,

            usage_count=
                usage_count,

            piece_library=
                piece_library,

            neighbor_sets=
                neighbor_sets,
        )

        if (
            best is None
            or score
            >
            best[
                "score"
            ]
        ):
            best = {
                "score":
                    float(
                        score
                    ),

                "assignment_by_board":
                    assignment_by_board,

                "usage_count":
                    usage_count,

                "attempt":
                    int(
                        attempt
                    ),
            }

    if best is None:
        raise RuntimeError(
            "Herringbone texture assignment search failed."
        )

    return best


def resize_piece_for_oriented_board(
    piece_image,
    board_length,
    board_width,
    orientation,
):
    """
    Source plank library is always canonical HORIZONTAL.

    horizontal board:
        H = width, W = length

    vertical board:
        first resize horizontal, then rotate 90 degrees clockwise
        H = length, W = width
    """

    horizontal = resize_piece_for_board(
        piece_image,
        board_length,
        board_width,
    )

    if orientation == "vertical":
        return cv2.rotate(
            horizontal,
            cv2.ROTATE_90_CLOCKWISE,
        )

    return horizontal


def build_herringbone_render_cache(
    piece_library,
    boards,
):
    cache = {}

    signatures = set()

    for board in boards:
        orientation = str(
            board.get(
                "orientation",
                "horizontal",
            )
        ).lower()

        board_length = int(
            board[
                "length_px"
            ]
        )

        board_width = int(
            board.get(
                "width_px",
                1,
            )
        )

        signatures.add(
            (
                board_length,
                board_width,
                orientation,
            )
        )

    for piece_id, piece in piece_library.items():
        for (
            board_length,
            board_width,
            orientation
        ) in signatures:
            cache[
                (
                    int(
                        piece_id
                    ),
                    int(
                        board_length
                    ),
                    int(
                        board_width
                    ),
                    orientation,
                )
            ] = resize_piece_for_oriented_board(
                piece_image=
                    piece[
                        "image"
                    ],

                board_length=
                    board_length,

                board_width=
                    board_width,

                orientation=
                    orientation,
            )

    return cache


def render_herringbone_textured_tile(
    canonical_width,
    canonical_height,
    boards,
    assignment_by_board,
    render_cache,
):
    canvas = np.zeros(
        (
            canonical_height,
            canonical_width,
            3,
        ),
        dtype=np.uint8,
    )

    for board in boards:
        board_id = int(
            board[
                "board_id"
            ]
        )

        piece_id = int(
            assignment_by_board[
                board_id
            ]
        )

        orientation = str(
            board.get(
                "orientation",
                "horizontal",
            )
        ).lower()

        board_length = int(
            board[
                "length_px"
            ]
        )

        board_width = int(
            board.get(
                "width_px",
                1,
            )
        )

        texture = render_cache[
            (
                piece_id,
                board_length,
                board_width,
                orientation,
            )
        ]

        if orientation == "horizontal":
            cursor = 0

            for fragment in board[
                "fragments"
            ]:
                x0 = int(
                    fragment[
                        "x0"
                    ]
                )

                x1 = int(
                    fragment[
                        "x1"
                    ]
                )

                y0 = int(
                    fragment[
                        "y0"
                    ]
                )

                y1 = int(
                    fragment[
                        "y1"
                    ]
                )

                fragment_length = (
                    x1
                    - x0
                )

                patch = texture[
                    :,
                    cursor:
                    cursor
                    + fragment_length,
                ]

                expected_h = (
                    y1
                    - y0
                )

                expected_w = (
                    x1
                    - x0
                )

                if patch.shape[
                    :2
                ] != (
                    expected_h,
                    expected_w,
                ):
                    patch = cv2.resize(
                        patch,
                        (
                            expected_w,
                            expected_h,
                        ),
                        interpolation=cv2.INTER_LINEAR,
                    )

                canvas[
                    y0:y1,
                    x0:x1,
                ] = patch

                cursor += (
                    fragment_length
                )

        elif orientation == "vertical":
            cursor = 0

            for fragment in board[
                "fragments"
            ]:
                x0 = int(
                    fragment[
                        "x0"
                    ]
                )

                x1 = int(
                    fragment[
                        "x1"
                    ]
                )

                y0 = int(
                    fragment[
                        "y0"
                    ]
                )

                y1 = int(
                    fragment[
                        "y1"
                    ]
                )

                fragment_length = (
                    y1
                    - y0
                )

                patch = texture[
                    cursor:
                    cursor
                    + fragment_length,
                    :,
                ]

                expected_h = (
                    y1
                    - y0
                )

                expected_w = (
                    x1
                    - x0
                )

                if patch.shape[
                    :2
                ] != (
                    expected_h,
                    expected_w,
                ):
                    patch = cv2.resize(
                        patch,
                        (
                            expected_w,
                            expected_h,
                        ),
                        interpolation=cv2.INTER_LINEAR,
                    )

                canvas[
                    y0:y1,
                    x0:x1,
                ] = patch

                cursor += (
                    fragment_length
                )

        else:
            raise RuntimeError(
                "Unsupported herringbone board orientation: "
                f"{orientation}"
            )

    return canvas


def draw_herringbone_assignment_debug(
    canonical_tile,
    boards,
    assignment_by_board,
    piece_library,
):
    debug = canonical_tile.copy()

    for board in boards:
        board_id = int(
            board[
                "board_id"
            ]
        )

        piece_id = int(
            assignment_by_board[
                board_id
            ]
        )

        orientation = str(
            board.get(
                "orientation",
                "horizontal",
            )
        ).lower()

        color = deterministic_color(
            10000
            +
            piece_id
            * 97
        )

        for fragment in board[
            "fragments"
        ]:
            x0 = int(
                fragment[
                    "x0"
                ]
            )

            x1 = int(
                fragment[
                    "x1"
                ]
            )

            y0 = int(
                fragment[
                    "y0"
                ]
            )

            y1 = int(
                fragment[
                    "y1"
                ]
            )

            cv2.rectangle(
                debug,
                (
                    x0,
                    y0,
                ),
                (
                    x1 - 1,
                    y1 - 1,
                ),
                color,
                2,
            )

        first = board[
            "fragments"
        ][
            0
        ]

        cx = int(
            (
                int(
                    first[
                        "x0"
                    ]
                )
                +
                int(
                    first[
                        "x1"
                    ]
                )
            )
            * 0.5
        )

        cy = int(
            (
                int(
                    first[
                        "y0"
                    ]
                )
                +
                int(
                    first[
                        "y1"
                    ]
                )
            )
            * 0.5
        )

        orientation_letter = (
            "H"
            if orientation == "horizontal"
            else "V"
        )

        cv2.putText(
            debug,
            f"B{board_id}/P{piece_id}/{orientation_letter}",
            (
                max(
                    0,
                    cx - 45,
                ),
                cy,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

    return debug


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 88)
print("PHASE 08 V2 - MAP SAM3 WOOD PIECES ONTO INSTALLER LAYOUT")
print("STRAIGHT + HERRINGBONE")
print("=" * 88)


# ------------------------------------------------------------
# Load Phase 07 V4
# ------------------------------------------------------------

flooring = load_flooring_layout()

canonical_width = flooring[
    "canonical_width"
]

canonical_height = flooring[
    "canonical_height"
]

output_rotation = flooring[
    "output_rotation"
]

material_orientation = flooring[
    "material_orientation"
]

boards = flooring[
    "boards"
]

rows = flooring[
    "rows"
]

installation_type = flooring[
    "installation_type"
]

installation_mode = flooring[
    "installation_mode"
]

installation_angle_deg = flooring[
    "installation_angle_deg"
]


print()
print(
    "Canonical installer tile:",
    canonical_width,
    "x",
    canonical_height,
)

print(
    "Installation type:",
    installation_type,
)

print(
    "Installation mode:",
    installation_mode,
)

print(
    "Installation angle:",
    f"{installation_angle_deg:.2f} degrees",
)

print(
    "Material orientation:",
    material_orientation,
)

print(
    "Periodic output rotation:",
    output_rotation,
)

print(
    "Boards:",
    len(
        boards
    ),
)

print(
    "Rows:",
    len(
        rows
    ),
)


# ------------------------------------------------------------
# Load SAM3 source plank library
# ------------------------------------------------------------

piece_library = load_piece_library(
    material_orientation
)

print()
print(
    "Usable SAM3 source planks:",
    len(
        piece_library
    ),
)


# ============================================================
# STRAIGHT INSTALLATION
# ============================================================

if installation_type == "straight":

    print()
    print("=" * 88)
    print("TEXTURE MAPPING MODE: STRAIGHT")
    print("=" * 88)

    board_by_id, row_sequences = build_board_index(
        rows,
        boards,
    )

    reference_length = int(
        flooring[
            "layout"
        ][
            "tile"
        ][
            "plank_length_px"
        ]
    )

    vertical_overlap_graph = build_vertical_overlap_graph(
        row_sequences=
            row_sequences,

        board_by_id=
            board_by_id,

        reference_length=
            reference_length,
    )

    best = search_best_assignment(
        piece_library=
            piece_library,

        row_sequences=
            row_sequences,

        board_by_id=
            board_by_id,

        vertical_overlap_graph=
            vertical_overlap_graph,
    )

    assignment_by_board = best[
        "assignment_by_board"
    ]

    assignment_by_row = best[
        "assignment_by_row"
    ]

    usage_count = best[
        "usage_count"
    ]

    render_cache = build_piece_render_cache(
        piece_library,
        board_by_id,
    )

    canonical_tile = render_textured_tile(
        canonical_width=
            canonical_width,

        canonical_height=
            canonical_height,

        boards=
            boards,

        assignment_by_board=
            assignment_by_board,

        render_cache=
            render_cache,
    )

    if SAVE_PIPELINE_DEBUG:
        canonical_debug = draw_assignment_debug(
            canonical_tile=
                canonical_tile,

            row_sequences=
                row_sequences,

            boards=
                boards,

            assignment_by_board=
                assignment_by_board,

            piece_library=
                piece_library,
        )

    assignment_mode_metadata = {
        "type":
            "straight",

        "attempts":
            int(
                SEARCH_ATTEMPTS
            ),

        "best_attempt":
            int(
                best[
                    "attempt"
                ]
            ),

        "best_score":
            float(
                best[
                    "score"
                ]
            ),
    }

    metadata_rows = []

    for row_index, row in enumerate(
        row_sequences
    ):
        board_ids = row[
            "board_ids"
        ]

        row_assignment = assignment_by_row[
            row_index
        ]

        metadata_rows.append(
            {
                "row_index":
                    int(
                        row[
                            "row_index"
                        ]
                    ),

                "board_ids":
                    [
                        int(
                            board_id
                        )
                        for board_id
                        in board_ids
                    ],

                "assigned_piece_ids":
                    [
                        int(
                            piece_id
                        )
                        for piece_id
                        in row_assignment
                    ],
            }
        )

    neighbor_count = None


# ============================================================
# HERRINGBONE INSTALLATION
# ============================================================

elif installation_type == "herringbone":

    print()
    print("=" * 88)
    print("TEXTURE MAPPING MODE: HERRINGBONE")
    print("=" * 88)

    board_by_id = build_generic_board_index(
        boards
    )

    board_map = rasterize_periodic_board_ids(
        canonical_width=
            canonical_width,

        canonical_height=
            canonical_height,

        boards=
            boards,
    )

    neighbor_sets, pair_touch_count = (
        build_periodic_neighbor_graph(
            board_map
        )
    )

    neighbor_count = int(
        len(
            pair_touch_count
        )
    )

    print()
    print(
        "Periodic physical-board neighbor pairs:",
        neighbor_count,
    )

    best = search_best_herringbone_assignment(
        piece_library=
            piece_library,

        board_by_id=
            board_by_id,

        neighbor_sets=
            neighbor_sets,
    )

    assignment_by_board = best[
        "assignment_by_board"
    ]

    usage_count = best[
        "usage_count"
    ]

    render_cache = build_herringbone_render_cache(
        piece_library=
            piece_library,

        boards=
            boards,
    )

    canonical_tile = render_herringbone_textured_tile(
        canonical_width=
            canonical_width,

        canonical_height=
            canonical_height,

        boards=
            boards,

        assignment_by_board=
            assignment_by_board,

        render_cache=
            render_cache,
    )

    if SAVE_PIPELINE_DEBUG:
        canonical_debug = draw_herringbone_assignment_debug(
            canonical_tile=
                canonical_tile,

            boards=
                boards,

            assignment_by_board=
                assignment_by_board,

            piece_library=
                piece_library,
        )

    assignment_mode_metadata = {
        "type":
            "herringbone",

        "attempts":
            int(
                SEARCH_ATTEMPTS
            ),

        "best_attempt":
            int(
                best[
                    "attempt"
                ]
            ),

        "best_score":
            float(
                best[
                    "score"
                ]
            ),

        "periodic_neighbor_pairs":
            int(
                neighbor_count
            ),
    }

    metadata_rows = []


else:
    raise RuntimeError(
        "Unsupported installation type from Phase 07 V4: "
        f"{installation_type}"
    )


# ------------------------------------------------------------
# Print assignment result
# ------------------------------------------------------------

print()
print(
    "Best texture-assignment attempt:",
    best[
        "attempt"
    ],
)

print(
    "Best assignment score:",
    f"{best['score']:.3f}",
)

print(
    "Piece usage:"
)

for piece_id in sorted(
    usage_count
):
    print(
        f"  piece {piece_id:02d}: "
        f"{usage_count[piece_id]}"
    )


# ------------------------------------------------------------
# Keep canonical periodic result.
#
# Phase 07 V4 intentionally stores output_rotation="none".
# Room direction is applied later in Phase 09 using
# installation_angle_deg.
# ------------------------------------------------------------

textured_tile = orient_image(
    canonical_tile,
    output_rotation,
)

if SAVE_PIPELINE_DEBUG:
    assignment_debug = orient_image(
        canonical_debug,
        output_rotation,
    )


# ------------------------------------------------------------
# Repeat/debug
# ------------------------------------------------------------

if SAVE_PIPELINE_DEBUG:
    canonical_repeat_preview = make_repeat_preview(
        canonical_tile
    )

if SAVE_PIPELINE_DEBUG:
    canonical_repeat_debug = make_repeat_debug(
        repeat_preview=
            canonical_repeat_preview,

        canonical_tile_width=
            canonical_width,

        canonical_tile_height=
            canonical_height,
    )

if SAVE_PIPELINE_DEBUG:
    repeat_preview = orient_image(
        canonical_repeat_preview,
        output_rotation,
    )

if SAVE_PIPELINE_DEBUG:
    repeat_debug = orient_image(
        canonical_repeat_debug,
        output_rotation,
    )


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

tile_path = (
    OUTPUT_DIR
    / "01_textured_tile.png"
)

assignment_debug_path = (
    OUTPUT_DIR
    / "02_assignment_debug.jpg"
)

repeat_preview_path = (
    OUTPUT_DIR
    / "03_repeat_preview_2x2.jpg"
)

repeat_debug_path = (
    OUTPUT_DIR
    / "04_repeat_debug_boundaries.jpg"
)


cv2.imwrite(
    str(
        tile_path
    ),
    textured_tile,
    [
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    ],
)

if SAVE_PIPELINE_DEBUG:
    cv2.imwrite(
        str(
            assignment_debug_path
        ),
        assignment_debug,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY,
        ],
    )

if SAVE_PIPELINE_DEBUG:
    cv2.imwrite(
        str(
            repeat_preview_path
        ),
        repeat_preview,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY,
        ],
    )

if SAVE_PIPELINE_DEBUG:
    cv2.imwrite(
        str(
            repeat_debug_path
        ),
        repeat_debug,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY,
        ],
    )


# ------------------------------------------------------------
# Metadata
# ------------------------------------------------------------

metadata = {
    "version":
        "sam3-texture-mapper-v2-straight-plus-herringbone",

    "source_material":
        str(
            MATERIAL_IMAGE
        ),

    "source_piece_layout":
        str(
            SAM3_PIECE_LAYOUT_JSON
        ),

    "installer_layout":
        str(
            FLOORING_LAYOUT_JSON
        ),

    "canonical_mapping_space": {
        "width_px":
            int(
                canonical_width
            ),

        "height_px":
            int(
                canonical_height
            ),

        "material_orientation":
            material_orientation,

        "final_output_rotation":
            output_rotation,

        "installation_type":
            installation_type,

        "installation_mode":
            installation_mode,

        "installation_angle_deg":
            float(
                installation_angle_deg
            ),
    },

    "assignment_search":
        assignment_mode_metadata,

    "source_piece_usage": {
        str(
            piece_id
        ):
            int(
                usage_count[
                    piece_id
                ]
            )

        for piece_id
        in sorted(
            usage_count
        )
    },

    "rows":
        metadata_rows,

    "board_assignments": {
        str(
            board_id
        ):
            int(
                piece_id
            )

        for board_id, piece_id
        in assignment_by_board.items()
    },

    "outputs": {
        "textured_tile":
            str(
                tile_path
            ),

        "assignment_debug":
            str(
                assignment_debug_path
            ),

        "repeat_preview":
            str(
                repeat_preview_path
            ),

        "repeat_debug":
            str(
                repeat_debug_path
            ),
    },
}


metadata_path = (
    OUTPUT_DIR
    / "texture_mapping.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        metadata,
        file,
        indent=2,
    )


# ------------------------------------------------------------
# Complete
# ------------------------------------------------------------

print()
print("=" * 88)
print("TEXTURE MAPPING V2 COMPLETE")
print("=" * 88)

print()
print(
    "Installation type:",
    installation_type,
)

print(
    "Installation mode:",
    installation_mode,
)

print(
    "Room installation angle:",
    f"{installation_angle_deg:.2f} degrees",
)

print()
print(
    "1. Final canonical textured tile:"
)
print(
    tile_path
)

print()
print(
    "2. Assignment debug:"
)
print(
    assignment_debug_path
)

print()
print(
    "3. 2x2 repeat preview:"
)
print(
    repeat_preview_path
)

print()
print(
    "4. Repeat preview with true periodic boundaries:"
)
print(
    repeat_debug_path
)

print()
print(
    "5. Metadata:"
)
print(
    metadata_path
)

print()
print(
    "IMPORTANT:"
)

if installation_type == "straight":
    print(
        "Straight boundary-crossing boards use one continuous "
        "source texture across their periodic fragments."
    )

else:
    print(
        "Herringbone horizontal AND vertical boundary-crossing boards "
        "use one continuous source texture across periodic fragments."
    )

print(
    "Phase 09 must rotate room-floor UV coordinates using "
    "installation_angle_deg; do not rotate this canonical texture tile."
)

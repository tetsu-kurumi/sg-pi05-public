"""
Generate BDDL task files for spatial-relation scene configurations in Libero.

Creates combinatorial (object_pair x spatial_relation) BDDL files where the
language instruction references the spatial relationship between two objects.

Task types:
  pick  — "Pick the bowl to the left of the plate"
           Goal: bowl ends up on the plate (always present as a target surface).
  place — "Place the bowl to the left of the plate"
           Goal: bowl ends up on top of the reference object.

Usage:
    python generate_bddl.py --output_dir ./bddl_files --task_type pick
    python generate_bddl.py --output_dir ./bddl_files --task_type place
    python generate_bddl.py --output_dir ./bddl_files --relations left_of right_of
    python generate_bddl.py --output_dir ./bddl_files --list_objects
"""

import argparse
import itertools
import json
import os
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Object registry — each entry maps an internal key to its BDDL type name
# and a short human-readable name for the language instruction.
# Only including objects that are graspable and make sense as pick targets.
# ---------------------------------------------------------------------------
OBJECTS = {
    "akita_black_bowl": "black bowl",
    "plate": "plate",
    "glazed_rim_porcelain_ramekin": "ramekin",
    "cookies": "cookie box",
    "cream_cheese": "cream cheese box",
    "butter": "butter",
    "milk": "milk carton",
    "alphabet_soup": "alphabet soup can",
    "ketchup": "ketchup bottle",
    "chocolate_pudding": "chocolate pudding box",
    "red_coffee_mug": "red mug",
    "porcelain_mug": "porcelain mug",
    "white_yellow_mug": "yellow and white mug",
    "moka_pot": "moka pot",
    "wine_bottle": "wine bottle",
}

# ---------------------------------------------------------------------------
# Spatial relation definitions
#
# Each relation specifies:
#   - language template: how it appears in the instruction
#   - obj1_xy / obj2_xy: (x, y) positions on the table surface
#
# Coordinate frame (from existing libero_spatial BDDL files):
#   x  -> front(+) / back(-)   (toward / away from robot)
#   y  -> left(+)  / right(-)  (from the robot's perspective)
#
# We keep objects in the y ∈ [0.10, 0.30] band so they are reachable and
# visible to the agentview camera.
# ---------------------------------------------------------------------------
@dataclass
class SpatialRelation:
    name: str               # internal key
    language: str           # "to the left of", etc.
    obj1_xy: tuple          # (x, y) of the target object
    obj2_xy: tuple          # (x, y) of the reference object


RELATIONS = {
    "left_of": SpatialRelation(
        name="left_of",
        language="to the left of",
        obj1_xy=(-0.15, 0.25),   # further left (higher y)
        obj2_xy=(0.05, 0.05),    # right
    ),
    "right_of": SpatialRelation(
        name="right_of",
        language="to the right of",
        obj1_xy=(0.05, 0.05),    # right
        obj2_xy=(-0.15, 0.25),   # left
    ),
    "in_front_of": SpatialRelation(
        name="in_front_of",
        language="in front of",
        obj1_xy=(0.12, 0.15),    # closer to robot (higher x)
        obj2_xy=(-0.10, 0.15),   # further from robot
    ),
    "behind": SpatialRelation(
        name="behind",
        language="behind",
        obj1_xy=(-0.15, 0.15),   # further from robot
        obj2_xy=(0.10, 0.15),    # closer to robot
    ),
    "next_to": SpatialRelation(
        name="next_to",
        language="next to",
        obj1_xy=(-0.02, 0.22),
        obj2_xy=(0.02, 0.08),
    ),
}

# Fixed furniture placements (always present for a valid kitchen scene)
FIXTURE_REGIONS = """\
      (cabinet_region
          (:target main_table)
          (:ranges (
              (0.02 -0.28 0.04 -0.26)
            )
          )
          (:yaw_rotation (
              (2.6613777765410678 2.7242096296128633)
            )
          )
      )"""


# ---------------------------------------------------------------------------
# BDDL generation
# ---------------------------------------------------------------------------
def make_bddl(
    obj1_key: str,
    obj2_key: str,
    relation: SpatialRelation,
    task_type: str = "pick",
) -> tuple[str, str]:
    """Generate a BDDL string and a descriptive filename.

    Args:
        obj1_key: target object to pick/place (must be in OBJECTS)
        obj2_key: reference object (must be in OBJECTS)
        relation: spatial relation between obj1 and obj2
        task_type: "pick"  — pick obj1, place it on a plate (plate always in scene)
                   "place" — pick obj1, place it on obj2

    Returns:
        (bddl_string, filename)
    """
    obj1_name = OBJECTS[obj1_key]
    obj2_name = OBJECTS[obj2_key]

    x1, y1 = relation.obj1_xy
    x2, y2 = relation.obj2_xy
    h = 0.01  # half-length of placement region

    if task_type == "pick":
        # "Pick up the bowl to the left of the ramekin and place it on the plate"
        # Goal: bowl ends up on a plate

        if obj2_key == "plate":
            # Reference object IS the plate — just place on it, no extra plate needed
            language = f"Pick up the {obj1_name} {relation.language} the {obj2_name} and place it on the plate"
            plate_region = ""
            extra_objects = ""
            extra_init = ""
            goal_section = f"    (And (Near {obj1_key}_1 {obj2_key}_1))"
        else:
            # Add a separate plate as the goal target
            language = f"Pick up the {obj1_name} {relation.language} the {obj2_name} and place it on the plate"
            plate_x, plate_y = 0.10, -0.15
            if obj1_key == "plate":
                # obj1 is a plate being picked — goal plate is plate_2
                plate_obj = "plate_2"
                extra_objects = f"\n    plate_2 - plate"
            else:
                plate_obj = "plate_1"
                extra_objects = f"\n    plate_1 - plate"

            plate_region = f"""
      (plate_region
          (:target main_table)
          (:ranges (
              ({plate_x - h:.4f} {plate_y - h:.4f} {plate_x + h:.4f} {plate_y + h:.4f})
            )
          )
      )"""
            extra_init = f"\n    (On {plate_obj} main_table_plate_region)"
            goal_section = f"    (And (Near {obj1_key}_1 {plate_obj}))"

    else:  # place
        # "Place the bowl to the left of the ramekin"
        # Goal: obj1 ends up on top of obj2
        language = f"Pick up the {obj1_name} and place it on the {obj2_name} {relation.language} it"
        plate_region = ""
        extra_objects = ""
        extra_init = ""
        goal_section = f"    (And (Near {obj1_key}_1 {obj2_key}_1))"

    # Assemble objects section
    objects_lines = f"    {obj1_key}_1 - {obj1_key}"
    if obj2_key != obj1_key:
        objects_lines += f"\n    {obj2_key}_1 - {obj2_key}"
    objects_lines += extra_objects

    bddl = f"""(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
      (obj1_region
          (:target main_table)
          (:ranges (
              ({x1 - h:.4f} {y1 - h:.4f} {x1 + h:.4f} {y1 + h:.4f})
            )
          )
      )
      (obj2_region
          (:target main_table)
          (:ranges (
              ({x2 - h:.4f} {y2 - h:.4f} {x2 + h:.4f} {y2 + h:.4f})
            )
          )
      ){plate_region}
{FIXTURE_REGIONS}
    )

  (:fixtures
    main_table - table
    wooden_cabinet_1 - wooden_cabinet
  )

  (:objects
{objects_lines}
  )

  (:obj_of_interest
    {obj1_key}_1
    {obj2_key}_1
  )

  (:init
    (On {obj1_key}_1 main_table_obj1_region)
    (On {obj2_key}_1 main_table_obj2_region){extra_init}
    (On wooden_cabinet_1 main_table_cabinet_region)
  )

  (:goal
{goal_section}
  )

)
"""

    # Filename encodes task type
    safe_lang = "_".join(language.lower().split())
    filename = f"KITCHEN_SCENE_SPATIAL_{safe_lang}.bddl"

    return bddl, filename


def generate_all(
    output_dir: str,
    relations: list[str] | None = None,
    objects: list[str] | None = None,
    task_type: str = "pick",
    max_pairs: int | None = None,
    seed: int = 0,
):
    """Generate BDDL files for all (or selected) object-pair × relation combos.

    Args:
        output_dir: directory to write BDDL files into
        relations: subset of relation keys to use (None = all)
        objects: subset of object keys to use (None = all)
        task_type: "pick" or "place"
        max_pairs: cap on number of object pairs per relation (for quick tests)
        seed: RNG seed for shuffling pairs when max_pairs is set
    """
    import random

    os.makedirs(output_dir, exist_ok=True)

    rel_keys = relations if relations else list(RELATIONS.keys())
    obj_keys = objects if objects else list(OBJECTS.keys())

    manifest = []  # tracks all generated tasks
    rng = random.Random(seed)

    for rel_key in rel_keys:
        rel = RELATIONS[rel_key]
        pairs = [(a, b) for a, b in itertools.permutations(obj_keys, 2)]
        if max_pairs is not None:
            rng.shuffle(pairs)
            pairs = pairs[:max_pairs]

        for obj1_key, obj2_key in pairs:
            bddl_str, filename = make_bddl(obj1_key, obj2_key, rel, task_type)
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "w") as f:
                f.write(bddl_str)

            manifest.append({
                "filename": filename,
                "task_type": task_type,
                "relation": rel_key,
                "target_object": obj1_key,
                "reference_object": obj2_key,
            })

    # Write manifest for downstream use
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {len(manifest)} BDDL files ({task_type}) in {output_dir}")
    print(f"Manifest written to {manifest_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate spatial BDDL files for Libero")
    parser.add_argument("--output_dir", type=str, default="./bddl_files",
                        help="Directory to write BDDL files")
    parser.add_argument("--relations", nargs="*", default=None,
                        choices=list(RELATIONS.keys()),
                        help="Subset of relations to generate (default: all)")
    parser.add_argument("--objects", nargs="*", default=None,
                        help=f"Subset of object keys (default: all). Options: {list(OBJECTS.keys())}")
    parser.add_argument("--task_type", type=str, default="pick",
                        choices=["pick", "place"],
                        help="'pick' = pick obj1, place on plate; 'place' = pick obj1, place on obj2")
    parser.add_argument("--max_pairs", type=int, default=None,
                        help="Max object pairs per relation (for quick tests)")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for shuffling pairs when max_pairs is set")
    parser.add_argument("--list_objects", action="store_true",
                        help="Print available objects and exit")
    parser.add_argument("--list_relations", action="store_true",
                        help="Print available relations and exit")
    args = parser.parse_args()

    if args.list_objects:
        print("Available objects:")
        for key, name in OBJECTS.items():
            print(f"  {key:40s} -> \"{name}\"")
        return

    if args.list_relations:
        print("Available spatial relations:")
        for key, rel in RELATIONS.items():
            print(f"  {key:15s} -> \"{rel.language}\" | obj1={rel.obj1_xy} obj2={rel.obj2_xy}")
        return

    generate_all(
        output_dir=args.output_dir,
        relations=args.relations,
        objects=args.objects,
        task_type=args.task_type,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

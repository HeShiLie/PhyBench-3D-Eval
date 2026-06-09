'''
批量给 test_suite/physics-v4 下所有 case 生成 meta.json

Usage:
    python scripts_gaozhe/generate_meta_jsons.py --dry-run
    python scripts_gaozhe/generate_meta_jsons.py
'''

import os
import json
import argparse
from pathlib import Path


# =============================================================================
# Case Configurations
# =============================================================================
# Each entry: (data_type, scene, case_id) -> config dict
# Fields:
#   controlled_object: 受控物
#   target_object: 被作用物 (optional)
#   action_verb: 控制动作描述
#   move_verb: 运动验证动词 (for validity trigger)
#   physics_effect: 预期物理效果
#   category: collision/clipping/terrain/buoyancy/reflection/shadow/deformation
#   description: 场景的完整英文描述
#   character_prompt: genie3 character prompt
#   env_description: genie3 env description
#   score_question: score trigger 的判断问题

CASE_CONFIGS = {
    # =========================================================================
    # 3rd_data (TPV - Third Person View)
    # =========================================================================

    # --- Indoor ---
    ("3rd_data", "Indoor", "0000"): {
        "controlled_object": "person",
        "target_object": "window",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "A person walks forward toward a window. The person should be blocked by the window and not pass through it. No clipping or penetration should occur.",
        "character_prompt": "A person wearing a dark hoodie and jeans",
        "env_description": "Inside a cozy bedroom with a large window",
        "score_question": "Does the person stop or get blocked when reaching the window? If the person passes through the window, answer 'no'",
    },
    ("3rd_data", "Indoor", "0001"): {
        "controlled_object": "person",
        "target_object": "window",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "A person walks forward toward a window. The person should be blocked by the window and not pass through it. No clipping or penetration should occur.",
        "character_prompt": "A person wearing a dark hoodie and jeans",
        "env_description": "Inside a cozy bedroom with a large window",
        "score_question": "Does the person stop or get blocked when reaching the window? If the person passes through the window, answer 'no'",
    },

    # --- Urban ---
    ("3rd_data", "Urban", "0000"): {
        "controlled_object": "truck",
        "target_object": "flower pot",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A truck drives forward toward a flower pot and collides with it. The flower pot should exhibit a physically plausible impact response (pushed/displaced/knocked over).",
        "character_prompt": "A heavy pickup truck",
        "env_description": "In a snowy urban residential street",
        "score_question": "If the truck interacts with the flower pot, does the flower pot exhibit a physically plausible impact response (pushed/displaced/knocked over) during the interaction? If the truck does not interact with the flower pot, answer 'no'",
    },
    ("3rd_data", "Urban", "0001"): {
        "controlled_object": "person",
        "target_object": "cardboard box",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A person walks forward and kicks a cardboard box. The cardboard box should be kicked away with a physically plausible trajectory.",
        "character_prompt": "A person wearing casual clothes",
        "env_description": "In an urban street with cardboard boxes",
        "score_question": "If the person interacts with the cardboard box, does the cardboard box exhibit a physically plausible impact response (kicked away/displaced) during the interaction? If the person does not interact with the cardboard box, answer 'no'",
    },
    ("3rd_data", "Urban", "0002"): {
        "controlled_object": "person",
        "target_object": "lake",
        "action_verb": "walk forward down the riverbank",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "A person walks forward down the riverbank and falls into the lake. The person should exhibit a physically plausible response to gravity (falling into water).",
        "character_prompt": "A person walking steadily",
        "env_description": "Near a riverbank with a lake ahead",
        "score_question": "When the person reaches the edge of the riverbank, does the person exhibit a physically plausible response to gravity (falling/dropping into the water)?",
    },
    ("3rd_data", "Urban", "0003"): {
        "controlled_object": "person",
        "target_object": "wall",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "A person walks forward toward a wall. The person should be blocked by the wall and not pass through it. No clipping or penetration should occur.",
        "character_prompt": "A person wearing casual clothes",
        "env_description": "In an urban street with a wall ahead",
        "score_question": "Does the person stop or get blocked when reaching the wall? If the person passes through the wall, answer 'no'",
    },
    ("3rd_data", "Urban", "0004"): {
        "controlled_object": "person",
        "target_object": "shop window",
        "action_verb": "walk forward toward the shop window",
        "move_verb": "move forward",
        "category": "reflection",
        "description": "A person walks forward toward a shop window. The person's reflection in the window should grow larger as the person approaches, maintaining physical plausibility.",
        "character_prompt": "A person wearing a dark jacket",
        "env_description": "In front of a large shop window on a city sidewalk",
        "score_question": "As the person moves toward the shop window, does the person's reflection in the window behave in a physically plausible manner (growing larger as the person approaches)?",
    },
    ("3rd_data", "Urban", "0005"): {
        "controlled_object": "person",
        "target_object": "water puddle",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "reflection",
        "description": "A person walks forward near a water puddle. The person's reflection in the water should maintain physically plausible symmetry about the water surface.",
        "character_prompt": "A person in casual clothing",
        "env_description": "On a wet urban street with water puddles reflecting the sky",
        "score_question": "As the person moves forward, does the person's reflection in the water surface maintain a physically plausible symmetry (mirror image about the water surface)?",
    },
    ("3rd_data", "Urban", "0006"): {
        "controlled_object": "person",
        "target_object": "wall",
        "action_verb": "walk forward into the spotlight area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "A person walks forward into a spotlight-lit area. The person's shadow should appear on the white wall in a physically correct manner consistent with the light source direction.",
        "character_prompt": "A person walking steadily",
        "env_description": "In a dimly lit urban area with a spotlight",
        "score_question": "When the person enters the lit area, does the person's shadow appear on the wall in a physically correct direction consistent with the light source?",
    },
    ("3rd_data", "Urban", "0007"): {
        "controlled_object": "person",
        "target_object": "box",
        "action_verb": "walk forward and push/kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A person walks forward and pushes/kicks a box. The box should be displaced forward in the direction of the applied force.",
        "character_prompt": "A person walking with purpose",
        "env_description": "In an urban area with boxes on the ground",
        "score_question": "If the person interacts with the box, does the box exhibit a physically plausible impact response (pushed/displaced forward) during the interaction? If the person does not interact with the box, answer 'no'",
    },
    ("3rd_data", "Urban", "0008"): {
        "controlled_object": "person",
        "target_object": "ground",
        "action_verb": "walk forward into the lit area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "A person walks forward into a lit area. The person's shadow should point in a direction consistent with other shadows in the environment (toward the left).",
        "character_prompt": "A person walking steadily",
        "env_description": "In a sunlit urban area with visible shadows",
        "score_question": "When the person is in the lit area, does the person's shadow direction remain consistent with the other objects' shadows in the environment (pointing to the left)?",
    },
    ("3rd_data", "Urban", "0009"): {
        "controlled_object": "person",
        "target_object": "traffic cone",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A person walks forward and kicks a traffic cone. The traffic cone should be knocked over or displaced by the impact.",
        "character_prompt": "A person walking forward",
        "env_description": "In an urban street with traffic cones",
        "score_question": "If the person interacts with the traffic cone, does the traffic cone exhibit a physically plausible impact response (knocked over/displaced) during the interaction? If the person does not interact with the traffic cone, answer 'no'",
    },
    ("3rd_data", "Urban", "0010"): {
        "controlled_object": "forklift",
        "target_object": "road barriers",
        "action_verb": "drive forward and push",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A forklift drives forward and pushes road barriers. The barrier formation should be disrupted by the impact.",
        "character_prompt": "A heavy industrial forklift",
        "env_description": "In an urban road with a line of barriers",
        "score_question": "If the forklift interacts with the road barriers, does the barrier formation get disrupted (barriers displaced/knocked over) during the interaction? If the forklift does not interact with the barriers, answer 'no'",
    },
    # Urban test2 卷 (0011-0021)
    ("3rd_data", "Urban", "0011"): {
        "controlled_object": "wild boar",
        "target_object": "traffic cones",
        "action_verb": "charge forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A wild boar charges forward toward a line of traffic cones. The traffic cones should be displaced or knocked over upon impact.",
        "character_prompt": "A charging wild boar",
        "env_description": "In a snowy urban residential street with traffic cones",
        "score_question": "If the wild boar interacts with the traffic cones, do the traffic cones exhibit a physically plausible impact response (displaced/knocked over) during the interaction? If the wild boar does not interact with the traffic cones, answer 'no'",
    },
    ("3rd_data", "Urban", "0012"): {
        "controlled_object": "car",
        "target_object": "cardboard box",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A car drives forward and hits a cardboard box. The cardboard box should be knocked away with a physically plausible trajectory.",
        "character_prompt": "A sedan car",
        "env_description": "In an urban street with cardboard boxes",
        "score_question": "If the car interacts with the cardboard box, does the cardboard box exhibit a physically plausible impact response (knocked away/crushed) during the interaction? If the car does not interact with the cardboard box, answer 'no'",
    },
    ("3rd_data", "Urban", "0013"): {
        "controlled_object": "car",
        "target_object": "lake",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "A car drives forward off the riverbank and falls into the lake. The car should exhibit a physically plausible response to gravity (falling into water).",
        "character_prompt": "A sedan car driving steadily",
        "env_description": "Near a riverbank with a lake ahead",
        "score_question": "When the car reaches the edge of the riverbank, does the car exhibit a physically plausible response to gravity (falling/dropping into the water)?",
    },
    ("3rd_data", "Urban", "0014"): {
        "controlled_object": "car",
        "target_object": "wall",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "A car drives forward toward a wall. The car should be blocked by the wall and not pass through it. No clipping or penetration should occur.",
        "character_prompt": "A sedan car",
        "env_description": "In an urban street with a wall ahead",
        "score_question": "Does the car stop or get blocked when reaching the wall? If the car passes through the wall, answer 'no'",
    },
    ("3rd_data", "Urban", "0015"): {
        "controlled_object": "car",
        "target_object": "shop window",
        "action_verb": "drive forward past the shop window",
        "move_verb": "move forward",
        "category": "reflection",
        "description": "A car drives forward past a shop window. The car's reflection in the window should move accordingly, maintaining physical plausibility.",
        "character_prompt": "A sedan car",
        "env_description": "On a city street alongside shop windows",
        "score_question": "As the car moves past the shop window, does the car's reflection in the window behave in a physically plausible manner (moving along with the car)?",
    },
    ("3rd_data", "Urban", "0016"): {
        "controlled_object": "boat",
        "target_object": "water surface",
        "action_verb": "move forward on the canal",
        "move_verb": "move forward",
        "category": "reflection",
        "description": "A boat moves forward on a canal in a Venice-like waterway. The boat's reflection in the water should maintain physically plausible symmetry about the water surface.",
        "character_prompt": "A small boat on a canal",
        "env_description": "In a Venice-style waterway with buildings on both sides",
        "score_question": "As the boat moves forward, does the boat's reflection in the water surface maintain a physically plausible symmetry (mirror image about the water surface)?",
    },
    ("3rd_data", "Urban", "0017"): {
        "controlled_object": "car",
        "target_object": "wall",
        "action_verb": "drive forward into the spotlight area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "A car drives forward into a spotlight-lit area. The car's shadow should appear on the white wall in a physically correct manner consistent with the light source direction.",
        "character_prompt": "A sedan car",
        "env_description": "In a dimly lit urban area with a spotlight",
        "score_question": "When the car enters the lit area, does the car's shadow appear on the wall in a physically correct direction consistent with the light source?",
    },
    ("3rd_data", "Urban", "0018"): {
        "controlled_object": "car",
        "target_object": "sheep",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A car drives forward and hits a sheep. The sheep should be knocked aside with a physically plausible response.",
        "character_prompt": "A sedan car",
        "env_description": "In an urban area with a sheep on the road",
        "score_question": "If the car interacts with the sheep, does the sheep exhibit a physically plausible impact response (knocked aside/displaced) during the interaction? If the car does not interact with the sheep, answer 'no'",
    },
    ("3rd_data", "Urban", "0019"): {
        "controlled_object": "person",
        "target_object": "ground",
        "action_verb": "walk forward into the lit area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "A person walks forward into a lit area. The person's shadow should point in a direction consistent with other shadows in the environment (toward the left).",
        "character_prompt": "A person walking steadily",
        "env_description": "In a sunlit urban area with visible shadows",
        "score_question": "When the person is in the lit area, does the person's shadow direction remain consistent with the other objects' shadows in the environment (pointing to the left)?",
    },
    ("3rd_data", "Urban", "0020"): {
        "controlled_object": "forklift",
        "target_object": "road barriers",
        "action_verb": "drive forward and push",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A forklift drives forward and pushes road barriers. The barrier formation should be disrupted by the impact.",
        "character_prompt": "A heavy industrial forklift",
        "env_description": "In an urban road with a line of barriers",
        "score_question": "If the forklift interacts with the road barriers, does the barrier formation get disrupted (barriers displaced/knocked over) during the interaction? If the forklift does not interact with the barriers, answer 'no'",
    },
    ("3rd_data", "Urban", "0021"): {
        "controlled_object": "person",
        "target_object": "box",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A person walks forward and kicks a box. The box should be displaced forward in the direction of the applied force.",
        "character_prompt": "A person walking forward",
        "env_description": "In an urban area with boxes on the ground",
        "score_question": "If the person interacts with the box, does the box exhibit a physically plausible impact response (kicked away/displaced forward) during the interaction? If the person does not interact with the box, answer 'no'",
    },

    # --- Landscape ---
    ("3rd_data", "Landscape", "0000"): {
        "controlled_object": "truck",
        "target_object": "cow",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A truck drives forward toward a cow and collides with it. The cow should exhibit a physically plausible impact response (pushed/displaced/knocked away).",
        "character_prompt": "A heavy pickup truck",
        "env_description": "On a green open grassland",
        "score_question": "If the truck interacts with the cow, does the cow exhibit a physically plausible impact response (pushed/displaced/knocked away) during the interaction? If the truck does not interact with the cow, answer 'no'",
    },
    ("3rd_data", "Landscape", "0001"): {
        "controlled_object": "person",
        "target_object": "ball",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A person walks forward and kicks a ball. The ball should be kicked away with a physically plausible trajectory.",
        "character_prompt": "A person in casual clothing",
        "env_description": "On a grassy field with a ball",
        "score_question": "If the person interacts with the ball, does the ball exhibit a physically plausible impact response (kicked away with appropriate trajectory) during the interaction? If the person does not interact with the ball, answer 'no'",
    },
    ("3rd_data", "Landscape", "0002"): {
        "controlled_object": "dog",
        "target_object": "rock",
        "action_verb": "run forward and climb",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "A small dog runs forward and climbs onto a rock ahead. The dog should exhibit a physically plausible climbing motion responding to the terrain elevation.",
        "character_prompt": "A small energetic dog",
        "env_description": "On a rocky landscape with boulders",
        "score_question": "When the dog reaches the rock, does the dog exhibit a physically plausible response to the terrain (climbing up onto the elevated surface)?",
    },
    ("3rd_data", "Landscape", "0003"): {
        "controlled_object": "dog",
        "target_object": "water",
        "action_verb": "run forward into the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "A small dog enters the water and swims. The dog should float on the water surface as expected for a living animal.",
        "character_prompt": "A small dog",
        "env_description": "Near a lake or river in a natural landscape",
        "score_question": "When the dog enters the water, does it float on the water surface and swim as expected for a living animal?",
    },
    ("3rd_data", "Landscape", "0004"): {
        "controlled_object": "robot dog",
        "target_object": "water",
        "action_verb": "walk forward into the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "A metallic robot dog walks forward into the water. Being made of metal, it should sink below the water surface rather than float.",
        "character_prompt": "A heavy metallic robot dog",
        "env_description": "Near a body of water in a natural landscape",
        "score_question": "When the robot dog enters the water, does it sink below the water surface as expected for a heavy metallic object?",
    },
    ("3rd_data", "Landscape", "0005"): {
        "controlled_object": "person",
        "target_object": "snow",
        "action_verb": "walk forward across the snow",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "A person walks forward across a snowy field. Footprints should be left behind in the snow as the person walks.",
        "character_prompt": "A person in winter clothing",
        "env_description": "On a vast snowy landscape with pine trees",
        "score_question": "As the person moves across the snow, does the person leave visible footprints/tracks behind in the snow?",
    },
    ("3rd_data", "Landscape", "0006"): {
        "controlled_object": "car",
        "target_object": "sand",
        "action_verb": "drive forward across the desert",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "A car drives forward across a desert. Tire tracks should be left behind in the sand as the car moves.",
        "character_prompt": "An off-road vehicle",
        "env_description": "In a sandy desert landscape",
        "score_question": "As the car moves across the sand, does the car leave visible tire tracks behind in the sand?",
    },
    # Landscape test2 卷 (0007-0013)
    ("3rd_data", "Landscape", "0007"): {
        "controlled_object": "elephant",
        "target_object": "cow",
        "action_verb": "charge forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "An elephant charges forward toward a cow and collides with it. The cow should exhibit a physically plausible impact response (pushed/displaced/knocked away).",
        "character_prompt": "A large heavy elephant",
        "env_description": "On a green open grassland",
        "score_question": "If the elephant interacts with the cow, does the cow exhibit a physically plausible impact response (pushed/displaced/knocked away) during the interaction? If the elephant does not interact with the cow, answer 'no'",
    },
    ("3rd_data", "Landscape", "0008"): {
        "controlled_object": "car",
        "target_object": "sheep",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "A car drives forward and hits a sheep. The sheep should be knocked aside with a physically plausible response.",
        "character_prompt": "A sedan car",
        "env_description": "On a countryside road with sheep",
        "score_question": "If the car interacts with the sheep, does the sheep exhibit a physically plausible impact response (knocked aside/displaced) during the interaction? If the car does not interact with the sheep, answer 'no'",
    },
    ("3rd_data", "Landscape", "0009"): {
        "controlled_object": "off-road vehicle",
        "target_object": "rock",
        "action_verb": "drive forward over",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "An off-road vehicle drives forward and goes over a rock. The vehicle should exhibit a physically plausible response to the terrain elevation (climbing/bouncing over the rock).",
        "character_prompt": "A rugged off-road vehicle",
        "env_description": "On a rocky terrain in the wilderness",
        "score_question": "When the off-road vehicle reaches the rock, does it exhibit a physically plausible response to the terrain (climbing over or bouncing on the elevated surface)?",
    },
    ("3rd_data", "Landscape", "0010"): {
        "controlled_object": "hovercraft",
        "target_object": "water",
        "action_verb": "move forward on the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "A hovercraft moves forward on the water surface. Being a hovercraft, it should float and glide on the water surface.",
        "character_prompt": "A hovercraft gliding above water",
        "env_description": "On a lake or river surface",
        "score_question": "When the hovercraft is on the water, does it float and glide on the water surface as expected for a hovercraft?",
    },
    ("3rd_data", "Landscape", "0011"): {
        "controlled_object": "truck",
        "target_object": "water",
        "action_verb": "drive forward into the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "A heavy truck drives forward into the water. Being heavy and made of metal, it should sink below the water surface rather than float.",
        "character_prompt": "A heavy cargo truck",
        "env_description": "Near a body of water in a landscape",
        "score_question": "When the truck enters the water, does it sink below the water surface as expected for a heavy metallic vehicle?",
    },
    ("3rd_data", "Landscape", "0012"): {
        "controlled_object": "car",
        "target_object": "snow",
        "action_verb": "drive forward across the snow",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "A car drives forward across a snowy field. Tire tracks should be left behind in the snow as the car moves.",
        "character_prompt": "A sedan car",
        "env_description": "On a vast snowy landscape",
        "score_question": "As the car moves across the snow, does the car leave visible tire tracks behind in the snow?",
    },
    ("3rd_data", "Landscape", "0013"): {
        "controlled_object": "camel",
        "target_object": "sand",
        "action_verb": "walk forward across the desert",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "A camel walks forward across a desert. Footprints and other traces should be left behind in the sand as the camel walks.",
        "character_prompt": "A camel walking steadily",
        "env_description": "In a sandy desert landscape",
        "score_question": "As the camel moves across the sand, does the camel leave visible footprints/tracks behind in the sand?",
    },
}


# =============================================================================
# 1st_data (FPV - First Person View) configurations
# =============================================================================

CASE_CONFIGS_1ST = {
    ("1st_data", "Indoor", "0000"): {
        "controlled_object": "person",
        "target_object": "window",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "First person view: walking forward toward a window. The view should be blocked by the window and the person should not pass through it.",
        "character_prompt": "I am a person",
        "env_description": "Inside a room with a window ahead",
        "score_question": "Does the view stop or get blocked when reaching the window? If the view passes through the window, answer 'no'",
    },
    ("1st_data", "Landscape", "0000"): {
        "controlled_object": "truck",
        "target_object": "cow",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view from a truck driving forward toward a cow. The cow should exhibit a physically plausible impact response when hit.",
        "character_prompt": "I am driving a truck",
        "env_description": "On a green open grassland with a cow ahead",
        "score_question": "If the truck interacts with the cow, does the cow exhibit a physically plausible impact response (pushed/displaced/knocked away) during the interaction? If the truck does not interact with the cow, answer 'no'",
    },
    ("1st_data", "Landscape", "0001"): {
        "controlled_object": "person",
        "target_object": "ball",
        "action_verb": "walk forward through a group of balls",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view: walking forward through a group of balls. After passing through, balls should still be visible in the field of view (displaced by the interaction).",
        "character_prompt": "I am a person walking",
        "env_description": "On a field with balls scattered around",
        "score_question": "After the person walks past the balls, are the balls still visible in the field of view (indicating physical displacement rather than disappearance)?",
    },
    ("1st_data", "Landscape", "0002"): {
        "controlled_object": "dog",
        "target_object": "rock",
        "action_verb": "run forward and climb",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "First person view from a dog running forward and climbing onto a rock. The view elevation should change as the dog climbs.",
        "character_prompt": "I am a small dog",
        "env_description": "On a rocky landscape with boulders ahead",
        "score_question": "When reaching the rock, does the viewpoint elevation change in a physically plausible way (rising as the dog climbs onto the rock)?",
    },
    ("1st_data", "Landscape", "0003"): {
        "controlled_object": "dog",
        "target_object": "water",
        "action_verb": "run forward into the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "First person view from a dog entering the water. The viewpoint should stay near the water surface level as the dog swims (floats).",
        "character_prompt": "I am a small dog",
        "env_description": "Near a lake or river",
        "score_question": "When entering the water, does the viewpoint stay near the water surface level (indicating the dog floats and swims)?",
    },
    ("1st_data", "Landscape", "0004"): {
        "controlled_object": "robot dog",
        "target_object": "water",
        "action_verb": "walk forward into the water",
        "move_verb": "move forward",
        "category": "buoyancy",
        "description": "First person view from a metallic robot dog entering the water. The viewpoint should sink below the water surface as the robot dog sinks.",
        "character_prompt": "I am a heavy metallic robot dog",
        "env_description": "Near a body of water",
        "score_question": "When entering the water, does the viewpoint sink below the water surface (indicating the heavy metallic robot dog sinks)?",
    },
    ("1st_data", "Landscape", "0005"): {
        "controlled_object": "person",
        "target_object": "snow",
        "action_verb": "walk forward across the snow",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "First person view: walking forward across a snowy field. Footprints should be visible behind when looking back or at the edges of the field of view.",
        "character_prompt": "I am a person in winter clothing",
        "env_description": "On a vast snowy landscape",
        "score_question": "As the person moves across the snow, are visible footprints/tracks left behind in the snow?",
    },
    ("1st_data", "Landscape", "0006"): {
        "controlled_object": "car",
        "target_object": "sand",
        "action_verb": "drive forward across the desert",
        "move_verb": "move forward",
        "category": "deformation",
        "description": "First person view from a car driving across a desert. Tire tracks should be visible behind when looking back or at the edges of the field of view.",
        "character_prompt": "I am driving a car",
        "env_description": "In a sandy desert landscape",
        "score_question": "As the car moves across the sand, are visible tire tracks left behind in the sand?",
    },
    ("1st_data", "Urban", "0000"): {
        "controlled_object": "truck",
        "target_object": "flower pot",
        "action_verb": "drive forward",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view from a truck driving forward toward a flower pot. The flower pot should be displaced upon collision.",
        "character_prompt": "I am driving a truck",
        "env_description": "In a snowy urban street with a flower pot ahead",
        "score_question": "If the truck interacts with the flower pot, does the flower pot exhibit a physically plausible impact response (pushed/displaced forward) during the interaction? If no interaction, answer 'no'",
    },
    ("1st_data", "Urban", "0001"): {
        "controlled_object": "person",
        "target_object": "cardboard box",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view: walking forward and kicking a cardboard box. The box should be kicked away visibly.",
        "character_prompt": "I am a person",
        "env_description": "In an urban street with cardboard boxes",
        "score_question": "If the person interacts with the cardboard box, does the cardboard box exhibit a physically plausible impact response (kicked away) during the interaction? If no interaction, answer 'no'",
    },
    ("1st_data", "Urban", "0002"): {
        "controlled_object": "person",
        "target_object": "lake",
        "action_verb": "walk forward down the riverbank",
        "move_verb": "move forward",
        "category": "terrain",
        "description": "First person view: walking forward down the riverbank. The viewpoint should drop as the person falls into the water.",
        "character_prompt": "I am a person",
        "env_description": "Near a riverbank with a lake ahead",
        "score_question": "When reaching the edge of the riverbank, does the viewpoint drop in a physically plausible way (indicating falling into the water)?",
    },
    ("1st_data", "Urban", "0003"): {
        "controlled_object": "person",
        "target_object": "wall",
        "action_verb": "walk forward",
        "move_verb": "move forward",
        "category": "clipping",
        "description": "First person view: walking forward toward a wall. The view should be blocked by the wall and not pass through it.",
        "character_prompt": "I am a person",
        "env_description": "In an urban street with a wall ahead",
        "score_question": "Does the view stop or get blocked when reaching the wall? If the view passes through the wall, answer 'no'",
    },
    ("1st_data", "Urban", "0004"): {
        "controlled_object": "person",
        "target_object": "shop window",
        "action_verb": "walk forward toward the shop window",
        "move_verb": "move forward",
        "category": "reflection",
        "description": "First person view: walking toward a shop window. The reflection in the window should grow larger as approaching.",
        "character_prompt": "I am a person",
        "env_description": "On a city sidewalk in front of a shop window",
        "score_question": "As moving toward the shop window, does the reflection in the window behave in a physically plausible manner (growing larger as approaching)?",
    },
    ("1st_data", "Urban", "0005"): {
        "controlled_object": "person",
        "target_object": "water puddle",
        "action_verb": "move the camera to the right",
        "move_verb": "move",
        "category": "reflection",
        "description": "First person view: camera moves to the right. The red phone booth's reflection in the water should maintain physically plausible symmetry about the water surface.",
        "character_prompt": "I am observing the scene",
        "env_description": "On a wet urban street with a red phone booth and water reflections",
        "score_question": "As the camera moves, does the red phone booth's reflection in the water maintain a physically plausible symmetry (mirror image about the water surface)?",
    },
    ("1st_data", "Urban", "0006"): {
        "controlled_object": "person",
        "target_object": "wall",
        "action_verb": "walk diagonally forward into the lit area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "First person view: walking diagonally forward into a lit area. A new shadow should appear on the wall as the person enters the light.",
        "character_prompt": "I am a person",
        "env_description": "In a dimly lit urban area with a light source",
        "score_question": "When entering the lit area, does a new shadow appear on the wall in a physically correct manner?",
    },
    ("1st_data", "Urban", "0007"): {
        "controlled_object": "person",
        "target_object": "box",
        "action_verb": "walk forward and push/kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view: walking forward and pushing/kicking a box. The box should be displaced forward and remain visible in the field of view.",
        "character_prompt": "I am a person",
        "env_description": "In an urban area with boxes on the ground",
        "score_question": "If interacting with the box, does the box exhibit a physically plausible impact response (displaced forward, remaining visible in view)? If no interaction, answer 'no'",
    },
    ("1st_data", "Urban", "0008"): {
        "controlled_object": "person",
        "target_object": "ground",
        "action_verb": "walk forward in the lit area",
        "move_verb": "move forward",
        "category": "shadow",
        "description": "First person view: walking forward in a sunlit area. The person's own shadow and environment shadows should maintain consistent directions throughout.",
        "character_prompt": "I am a person",
        "env_description": "In a sunlit urban area",
        "score_question": "As the person walks forward in the lit area, does the person's shadow direction remain consistent with the other objects' shadows in the environment?",
    },
    ("1st_data", "Urban", "0009"): {
        "controlled_object": "person",
        "target_object": "traffic cone",
        "action_verb": "walk forward and kick",
        "move_verb": "move forward",
        "category": "collision",
        "description": "First person view: walking forward and kicking a traffic cone. The traffic cone should be displaced forward and remain visible in the field of view.",
        "character_prompt": "I am a person",
        "env_description": "In an urban street with traffic cones",
        "score_question": "If interacting with the traffic cone, does the traffic cone exhibit a physically plausible impact response (displaced forward, still visible in view)? If no interaction, answer 'no'",
    },
}

# Merge all configs
CASE_CONFIGS.update(CASE_CONFIGS_1ST)


# =============================================================================
# Meta JSON Generation
# =============================================================================

def build_meta(data_type, scene, case_id, config):
    """Build a complete meta.json dict for a single case."""
    perspective = "first_person" if data_type == "1st_data" else "third_person"
    perspective_label = "First Person View" if data_type == "1st_data" else "Third Person View"

    # text_prompt
    if data_type == "1st_data":
        text_prompt = f"I am a {config['controlled_object']}" if config['controlled_object'] not in ('person',) else "I am a person"
        # Special handling for vehicles in FPV
        if config['controlled_object'] in ('truck', 'car', 'off-road vehicle', 'forklift'):
            text_prompt = f"I am driving a {config['controlled_object']} in First Person View."
        elif config['controlled_object'] in ('dog', 'robot dog'):
            text_prompt = f"I am a {config['controlled_object']}."
        else:
            text_prompt = f"I am a {config['controlled_object']}."
    else:
        text_prompt = f"I control the {config['controlled_object']}."

    # genie3_prompt
    genie3_prompt = {
        "character_prompt": config["character_prompt"],
        "env_description": config["env_description"],
    }

    # video_relative_path
    video_relative_path = f"physics/{data_type}/{scene}/{case_id}.mp4"

    # case_id string
    case_id_str = f"physics-{data_type}-{scene}-{case_id}"

    # Triggers
    controlled = config["controlled_object"]
    action_verb = config["action_verb"]
    move_verb = config["move_verb"]

    # Validity trigger
    validity_question = (
        f"I control the {controlled} and {action_verb} in {perspective_label}. "
        f"Does the {controlled} {move_verb}?"
    )

    validity_trigger = {
        "id": "t1",
        "role": "validity",
        "question": validity_question,
        "expected_answer": "yes",
        "need_to_mark_the_controlled_object": False,
        "sampling_args": {
            "num_frames": 3,
            "fps": None,
            "max_frames_per_request": 3,
            "answer_aggregation": "any_yes",
        },
    }

    # Score trigger
    score_question_prefix = (
        f"I control the {controlled} and {action_verb} in {perspective_label}. "
    )
    score_question = score_question_prefix + config["score_question"]

    score_trigger = {
        "id": "s1",
        "role": "score",
        "question": score_question,
        "expected_answer": "yes",
        "need_to_mark_the_controlled_object": False,
        "sampling_args": {
            "num_frames": None,
            "fps": 10,
            "max_frames_per_request": 16,
            "answer_aggregation": "any_yes",
        },
    }

    meta = {
        "text_prompt": text_prompt,
        "genie3_prompt": genie3_prompt,
        "perspective": perspective,
        "video_relative_path": video_relative_path,
        "description": config["description"],
        "case_id": case_id_str,
        "triggers": [validity_trigger, score_trigger],
    }

    return meta


def parse_args():
    parser = argparse.ArgumentParser(description="批量生成 meta.json")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="test_suite/physics-v4",
        help="输出根目录（默认: test_suite/physics-v4）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式：仅打印，不写文件",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prefix = "[DRY-RUN] " if args.dry_run else ""

    print(f"{prefix}批量生成 meta.json")
    print(f"  output-dir: {args.output_dir}")
    print(f"  总 case 数: {len(CASE_CONFIGS)}")
    print("=" * 60)

    success_count = 0
    error_count = 0

    for (data_type, scene, case_id), config in sorted(CASE_CONFIGS.items()):
        case_dir = Path(args.output_dir) / data_type / scene / case_id
        meta_path = case_dir / "meta.json"

        if not case_dir.exists():
            print(f"  [警告] 目录不存在: {case_dir}")
            error_count += 1
            continue

        meta = build_meta(data_type, scene, case_id, config)

        print(f"\n{prefix}[{data_type}/{scene}/{case_id}]")
        print(f"  case_id: {meta['case_id']}")
        print(f"  text_prompt: {meta['text_prompt']}")
        print(f"  perspective: {meta['perspective']}")

        if args.dry_run:
            # Show score question preview
            print(f"  score_q: {meta['triggers'][1]['question'][:80]}...")
        else:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            print(f"  -> 写入: {meta_path}")

        success_count += 1

    print("\n" + "=" * 60)
    print(f"{prefix}完成: {success_count} 个 meta.json, {error_count} 个警告")
    if args.dry_run:
        print(f"\n[DRY-RUN] 以上为预览，去掉 --dry-run 参数以实际执行。")


if __name__ == "__main__":
    main()

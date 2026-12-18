"""COCO object vocabulary with surface-form synonyms.

Used for (a) matching object mentions in generated text and (b) CHAIR-style
hallucination scoring. Synonym lists are adapted from the CHAIR protocol of
Rohrbach et al. (EMNLP 2018) and trimmed to common surface forms.
"""
import re

SYNONYMS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls",
               "child", "children", "kid", "kids", "baby", "babies", "player", "players", "guy", "guys",
               "lady", "ladies", "skier", "skiers", "surfer", "surfers", "skateboarder", "snowboarder",
               "rider", "riders", "pedestrian", "pedestrians", "toddler", "adult", "adults", "teenager",
               "crowd", "chef", "worker", "workers", "batter", "pitcher", "catcher", "umpire", "tourist",
               "tourists", "friend", "friends", "couple", "family", "mother", "father", "son", "daughter"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes", "cycle"],
    "car": ["car", "cars", "taxi", "taxis", "sedan", "suv", "vehicle", "vehicles"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "scooters", "moped"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "jet", "jets", "aircraft", "airliner"],
    "bus": ["bus", "buses", "busses"],
    "train": ["train", "trains", "locomotive", "locomotives", "tram", "trolley"],
    "truck": ["truck", "trucks", "pickup", "lorry"],
    "boat": ["boat", "boats", "ship", "ships", "sailboat", "sailboats", "kayak", "canoe", "yacht", "ferry"],
    "traffic light": ["traffic light", "traffic lights", "stoplight", "stop light", "traffic signal"],
    "fire hydrant": ["fire hydrant", "hydrant", "hydrants"],
    "stop sign": ["stop sign", "stop signs"],
    "parking meter": ["parking meter", "parking meters", "meter"],
    "bench": ["bench", "benches"],
    "bird": ["bird", "birds", "pigeon", "pigeons", "seagull", "seagulls", "duck", "ducks", "goose",
             "geese", "parrot", "owl", "eagle", "swan", "swans"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty"],
    "dog": ["dog", "dogs", "puppy", "puppies", "pup"],
    "horse": ["horse", "horses", "pony", "ponies", "foal"],
    "sheep": ["sheep", "lamb", "lambs", "ram"],
    "cow": ["cow", "cows", "cattle", "bull", "bulls", "calf", "calves", "oxen"],
    "elephant": ["elephant", "elephants"],
    "bear": ["bear", "bears", "teddy"],
    "zebra": ["zebra", "zebras"],
    "giraffe": ["giraffe", "giraffes"],
    "backpack": ["backpack", "backpacks", "knapsack"],
    "umbrella": ["umbrella", "umbrellas", "parasol"],
    "handbag": ["handbag", "handbags", "purse", "purses"],
    "tie": ["tie", "ties", "necktie"],
    "suitcase": ["suitcase", "suitcases", "luggage", "baggage"],
    "frisbee": ["frisbee", "frisbees"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard", "snowboards"],
    "sports ball": ["ball", "balls", "football", "soccer ball", "baseball", "basketball", "tennis ball"],
    "kite": ["kite", "kites"],
    "baseball bat": ["baseball bat", "bat", "bats"],
    "baseball glove": ["baseball glove", "glove", "gloves", "mitt"],
    "skateboard": ["skateboard", "skateboards"],
    "surfboard": ["surfboard", "surfboards", "surf board"],
    "tennis racket": ["tennis racket", "racket", "rackets", "racquet"],
    "bottle": ["bottle", "bottles"],
    "wine glass": ["wine glass", "wine glasses", "wineglass"],
    "cup": ["cup", "cups", "mug", "mugs"],
    "fork": ["fork", "forks"],
    "knife": ["knife", "knives"],
    "spoon": ["spoon", "spoons"],
    "bowl": ["bowl", "bowls"],
    "banana": ["banana", "bananas"],
    "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwiches", "burger", "burgers", "hamburger"],
    "orange": ["orange", "oranges"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot", "carrots"],
    "hot dog": ["hot dog", "hot dogs", "hotdog", "hotdogs"],
    "pizza": ["pizza", "pizzas"],
    "donut": ["donut", "donuts", "doughnut", "doughnuts"],
    "cake": ["cake", "cakes", "cupcake", "cupcakes"],
    "chair": ["chair", "chairs", "stool", "stools"],
    "couch": ["couch", "couches", "sofa", "sofas"],
    "potted plant": ["potted plant", "potted plants", "houseplant", "plant pot", "flower pot", "flowerpot"],
    "bed": ["bed", "beds"],
    "dining table": ["table", "tables", "dining table", "desk"],
    "toilet": ["toilet", "toilets"],
    "tv": ["tv", "tvs", "television", "televisions"],
    "laptop": ["laptop", "laptops", "notebook computer"],
    "mouse": ["computer mouse", "mouse"],
    "remote": ["remote", "remotes", "remote control", "controller"],
    "keyboard": ["keyboard", "keyboards"],
    "cell phone": ["cell phone", "phone", "phones", "cellphone", "smartphone", "mobile phone"],
    "microwave": ["microwave", "microwaves"],
    "oven": ["oven", "ovens", "stove"],
    "toaster": ["toaster", "toasters"],
    "sink": ["sink", "sinks"],
    "refrigerator": ["refrigerator", "refrigerators", "fridge", "fridges"],
    "book": ["book", "books"],
    "clock": ["clock", "clocks"],
    "vase": ["vase", "vases"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddy bears", "stuffed animal", "stuffed bear"],
    "hair drier": ["hair drier", "hair dryer", "hairdryer", "blow dryer"],
    "toothbrush": ["toothbrush", "toothbrushes"],
}

# Phrases whose head noun would otherwise be mis-matched (e.g. "hot dog" is not a dog).
_BLOCKERS = ["hot dog", "hot dogs", "teddy bear", "teddy bears", "stuffed bear", "baseball bat",
             "baseball glove", "tennis racket", "tennis ball", "soccer ball", "computer mouse",
             "wine glass", "wine glasses", "traffic light", "stop sign", "fire hydrant", "parking meter",
             "potted plant", "dining table", "cell phone", "hair dryer", "orange juice", "apple pie"]

_entries = sorted(((s, cat) for cat, syns in SYNONYMS.items() for s in syns), key=lambda x: -len(x[0]))
_PATTERNS = [(re.compile(r"\b" + re.escape(s) + r"\b"), cat) for s, cat in _entries]


def mentioned_objects(text: str) -> set:
    """Return the set of COCO categories mentioned in `text` (longest match first)."""
    t = " " + text.lower() + " "
    found = set()
    for pat, cat in _PATTERNS:
        if pat.search(t):
            found.add(cat)
            t = pat.sub(" ", t)  # consume so that 'hot dog' is not also counted as 'dog'
    return found


def chair(text: str, gt_objects) -> dict:
    """CHAIR-style hallucination statistics for one text."""
    gt = set(gt_objects)
    men = mentioned_objects(text)
    hall = men - gt
    return {"mentioned": sorted(men), "hallucinated": sorted(hall),
            "n_mentioned": len(men), "n_hall": len(hall), "any_hall": int(len(hall) > 0),
            "coverage": len(men & gt) / max(1, len(gt))}

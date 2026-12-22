"""Label sets shared by indexing and diffing (no heavy imports, so the CPU tests can use them)."""

# The room itself, not things in it: used to align scans, never reported as a change.
# (A noisy splat leaves small floor/wall fragments that would otherwise be "added" or "removed".)
STRUCTURE_LABELS = {"floor", "wall", "ceiling"}

# What an object can be called: the closest of these is its name. (Search is not limited to them.)
#
# Left out on purpose: flat, plain things (paper, photo, poster, folder, whiteboard, bed sheet). To
# SigLIP a cut-out of bare wall looks like a sheet of paper: with "paper" in this list, 140 of 224
# objects in the test rooms changed their name, nearly all of them pieces of floor and wall that
# would then have been reported as things.
VOCABULARY = [
    # furniture
    "chair", "armchair", "office chair", "stool", "bench", "table", "coffee table", "nightstand",
    "desk", "sofa", "bed", "mattress", "pillow", "blanket", "lamp", "bookshelf", "shelf", "cabinet",
    "drawer", "wardrobe", "mirror", "picture frame", "clock", "curtain", "rug", "door", "window",
    # desk and electronics
    "book", "pen", "pencil case", "scissors", "laptop", "computer", "monitor", "keyboard",
    "computer mouse", "tablet", "phone", "charger", "cable", "power strip", "printer", "speaker",
    "headphones", "television", "remote control", "game controller", "router", "camera",
    "light switch", "light bulb", "fan", "ceiling fan", "air conditioner", "heater",
    # kitchen
    "cup", "mug", "glass", "bottle", "water bottle", "plate", "bowl", "spoon", "pan", "pot", "kettle",
    "toaster", "microwave", "oven", "stove", "refrigerator", "sink", "washing machine", "dish rack",
    "food", "fruit", "snack packet",
    # clothes and bags
    "bag", "backpack", "handbag", "suitcase", "shoe", "sandals", "slippers", "clothes", "jacket",
    "shirt", "trousers", "socks", "hat", "towel", "umbrella", "helmet", "watch", "glasses", "wallet", "keys",
    # around the house
    "box", "cardboard box", "basket", "laundry basket", "trash can", "bucket", "broom", "mop",
    "vacuum cleaner", "tissue box", "soap bottle", "shampoo bottle", "toothbrush", "medicine",
    "candle", "vase", "flower", "plant", "toy", "toy car", "teddy bear", "football", "cricket bat",
    "dumbbell", "yoga mat", "guitar", "bicycle", "person", "cat", "dog", "stairs", "railing",
    # plain shapes, and the test rooms' objects
    "cube", "ball", "red cube", "blue box", "green ball", "yellow cube", "purple box", "orange ball",
    "white ball",
    # the room itself
    "floor", "wall", "ceiling", "wooden floor", "tiled floor", "brick wall",
]

# Said differently, meant the same: more ways to recognise the room itself.
SAME = {"wooden floor": "floor", "tiled floor": "floor", "brick wall": "wall"}
NAMES = [SAME.get(w, w) for w in VOCABULARY]

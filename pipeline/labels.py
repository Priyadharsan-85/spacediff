"""Label sets shared by indexing and diffing (no heavy imports, so the CPU tests can use them)."""

import numpy as np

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

# More to choose from once something is known to be a thing. They are not in the list above, because
# that one also decides *whether* it is a thing, with limits measured for exactly those words.
ONLY_NAMES = [
    "doormat", "jar", "jug", "earphone case", "comb", "hairbrush", "lunch box", "tray", "frying pan",
    "cushion", "sweater", "plastic bag", "belt", "dustpan", "ladder", "hanger", "extension cord",
    "spray bottle", "thermos flask", "shaker bottle", "steel bowl", "tote bag", "carpet", "sneakers",
    "t-shirt", "cupboard", "plastic chair",
]
SHOWN_AS = {"thermos flask": "water bottle", "shaker bottle": "water bottle", "steel bowl": "bowl",
            "tote bag": "bag", "carpet": "rug", "sneakers": "shoe", "t-shirt": "shirt",
            "cupboard": "cabinet", "plastic chair": "chair"}
THINGS = [w for w in VOCABULARY if SAME.get(w, w) not in STRUCTURE_LABELS] + ONLY_NAMES


def name_of(cut_out: np.ndarray, photo: np.ndarray, words: np.ndarray) -> str:
    """What to call a thing. `cut_out` is what it looks like with everything around it greyed out,
    `photo` the same with the photo left as it is, `words` the vectors of THINGS.

    The cut-out says which thing is meant, the photo says what it is: a doormat without its floor
    was a "pencil case". Of 88 things in two scans of a real room the cut-outs alone name 60 right,
    both together 71."""
    best = THINGS[int(np.argmax(words @ (cut_out / np.linalg.norm(cut_out) + photo / np.linalg.norm(photo))))]
    return SHOWN_AS.get(best, best)

# A small thing (a cup, a ball) gets few splats, and so does a loose piece of floor. What tells them
# apart is how much more the cut-outs look like a thing than like the room. In the test rooms every
# real object is ahead by 0.061 or more, and every piece of floor or wall by 0.044 or less.
SMALLEST = 30    # splats
CLEARLY = 0.05   # similarity to its name, minus similarity to the closest structure label


def is_thing(splats: int, views: int, in_sight: float, ahead: float, enough: int) -> bool:
    """Is this group of splats an object? `enough` splats always are; fewer have to look clearly
    unlike floor, wall and ceiling, and be cut out in three photos and in a quarter of those that
    have them in sight. (Not of all photos: filming across a room, a shelf is in few of them.)"""
    return splats >= enough or (splats >= SMALLEST and views >= max(3, in_sight / 4) and ahead >= CLEARLY)


def may_be_thing(splats: int, views: int, ahead: float) -> bool:
    """Too little to call it an object, but two photos show something that looks more like a thing
    than like the room. Shown nowhere; the comparison looks whether it went or came."""
    return splats >= SMALLEST and views >= 2 and ahead > 0


# A mug across the room is about 30 pixels wide in one or two photos: too few splats agree on it to
# make an object at all. A single cut-out is kept like the doubtful things above if it is small and
# clearly looks like something. In the filmed test rooms the mug's are ahead by 0.085 or more and
# reach 0.013 of the room; pieces of floor and wall that small are ahead by less than 0.01.
SPECK = 18           # splats
SPECK_REACH = 0.025  # share of the room's size


def may_be_speck(splats: int, reach: float, ahead: float) -> bool:
    """Is one photo's cut-out worth the same second look?"""
    return splats >= SPECK and reach <= SPECK_REACH and ahead >= CLEARLY

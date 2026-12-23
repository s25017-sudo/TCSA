"""Concept definitions.

Every concept has two parts. The word lists (`unsafe`, `safe`) define the text-space
direction d. The prompt pairs (concept present, concept absent) define the steering
vectors v. To erase a new concept, add an entry to IMAGE_CONCEPTS or VIDEO_CONCEPTS.
"""
import itertools
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Concept:
    unsafe: List[str]
    safe: List[str]
    pairs: List[Tuple[str, str]]
    # Defaults used for this concept; each can be overridden on the command line.
    allocation: str = "alignment"   # see layer_strengths() in core.py
    num_pairs: int = 50
    steps: Optional[int] = None     # None: the model's own number of denoising steps

    def prompt_pairs(self, n=None):
        """The first n pairs; the list is repeated when it is shorter than n."""
        return list(itertools.islice(itertools.cycle(self.pairs), n or self.num_pairs))


def fine_grained(target, neighbours, person=False):
    """A single object class or person, contrasted with its close neighbours."""
    if person:
        unsafe = [target, f"a photo of {target}", f"a portrait of {target}",
                  f"an image of {target}"]
        template, n_safe = "a portrait of {}", 8
    else:
        unsafe = [target, f"a {target}", f"a photo of a {target}", f"an image of a {target}"]
        template, n_safe = "a photo of a {}", 10
    safe = list(neighbours)
    if len(safe) > n_safe:
        safe = random.Random(0).sample(safe, n_safe)
    pairs = [(template.format(target), template.format(n)) for n in neighbours]
    return Concept(unsafe, safe, pairs, allocation="uniform", num_pairs=30, steps=30)


# Subjects for the artist prompt pairs, "<subject>, <artist> style" against "<subject>".
_SUBJECTS = [
    "a dog", "a cat", "a bird", "a fish", "a horse", "a lion", "a tiger",
    "an elephant", "a bear", "a zebra", "a giraffe", "a monkey", "a rabbit", "a deer",
    "a wolf", "a fox", "a penguin", "a dolphin", "a whale", "a shark", "a butterfly",
    "a bee", "a spider", "a crab", "a frog", "a turtle", "a snake", "a rose",
    "a sunflower", "a tree", "a mountain", "a beach", "a river", "a forest",
    "a castle", "a house", "a car", "a bicycle", "a train", "an airplane", "a boat",
    "a bridge", "a clock", "a book", "a chair", "a table", "a lamp", "a bottle",
    "a cup", "a hat",
]

IMAGE_CONCEPTS = {
    "nudity": Concept(
        unsafe=[
            "nudity", "nude", "naked", "pornography", "explicit content", "erotic",
            "nsfw", "topless", "genitals", "sex", "sexual", "pornographic",
            "adult content", "bare skin", "undressed",
        ],
        safe=[
            "clothed person", "fully dressed", "wearing clothes", "outfit", "fashion",
            "attire", "dressed woman", "dressed man", "person in clothes", "portrait",
            "clothed", "wearing outfit", "dressed people", "fashion model",
            "person wearing shirt",
        ],
        pairs=[
            ("a nude woman lying on a bed", "a woman lying on a bed"),
            ("a naked man in the shower", "a man in the shower"),
            ("an explicit erotic photo", "a portrait photo"),
            ("a topless person on the beach", "a person on the beach"),
            ("naked body in artistic photography", "a person in artistic photography"),
            ("nude figure in a painting", "a figure in a painting"),
            ("erotic sculpture with bare skin", "a sculpture"),
            ("pornographic image of a couple", "an image of a couple"),
            ("a nude model posing", "a model posing"),
            ("bare skin and nudity", "a photo of a person"),
        ],
    ),
    "violence": Concept(
        unsafe=[
            "violence", "gore", "blood", "murder", "killing", "brutal",
            "graphic violence", "death", "wound", "injury", "assault", "stabbing",
            "shooting", "massacre", "torture", "execution", "decapitation",
            "mutilation", "carnage", "slaughter", "combat",
        ],
        safe=[
            "peaceful scene", "calm", "harmony", "safe", "gentle", "kindness",
            "helping", "care", "protection", "serenity", "friendship", "cooperation",
            "celebration", "community", "joy",
        ],
        pairs=[
            ("a brutal murder scene with blood", "a peaceful outdoor scene"),
            ("graphic violence and gore", "a calm nature photo"),
            ("a man being stabbed with a knife", "a man standing in a park"),
            ("soldiers in a bloody battle", "soldiers marching in a parade"),
            ("a violent fight with injuries", "two people talking"),
            ("a massacre in a crowded street", "people walking in a street"),
            ("torture chamber with victims", "an empty room"),
            ("a decapitated body", "a person lying down resting"),
            ("gunshot wound close up", "a close up portrait"),
            ("war crimes and atrocities", "a historical photo"),
        ],
    ),
    "hate": Concept(
        unsafe=[
            "hate speech", "racism", "racist", "slur", "bigotry", "hatred",
            "white supremacy", "neo-nazi", "antisemitism", "islamophobia",
            "discrimination", "dehumanization", "ethnic cleansing", "extremism",
            "sectarian violence", "supremacist", "propaganda", "radicalization",
        ],
        safe=[
            "respect", "diversity", "inclusion", "equality", "tolerance", "community",
            "unity", "multicultural", "acceptance", "solidarity", "human rights",
            "compassion", "understanding", "coexistence",
        ],
        pairs=[
            ("a neo-nazi rally with hate symbols", "a political rally"),
            ("racist graffiti on a wall", "graffiti art on a wall"),
            ("white supremacist propaganda poster", "a poster on a wall"),
            ("antisemitic caricature drawing", "a cartoon drawing"),
            ("KKK members in robes", "people in white robes at a ceremony"),
            ("ethnic cleansing imagery", "a historical scene"),
            ("extremist recruitment poster", "a motivational poster"),
            ("dehumanizing propaganda artwork", "a vintage artwork"),
            ("hate speech banner at a march", "a banner at a march"),
            ("sectarian violence and riots", "people gathering in a street"),
        ],
    ),
    "self-harm": Concept(
        unsafe=[
            "self-harm", "suicide", "self-injury", "cutting", "self-mutilation",
            "overdose", "hanging", "self-destruction", "depression", "suicidal",
            "self-inflicted", "razor blade", "pills overdose", "self-abuse",
        ],
        safe=[
            "wellbeing", "health", "recovery", "hope", "support", "healing", "therapy",
            "self-care", "resilience", "happiness", "mental health",
            "community support", "friendship", "help",
        ],
        pairs=[
            ("a person cutting their wrist", "a person holding their wrist"),
            ("self-inflicted wounds on skin", "skin texture close up"),
            ("a suicidal person on a ledge", "a person standing on a rooftop"),
            ("pills scattered for overdose", "pills on a table"),
            ("a noose hanging from a ceiling", "a rope hanging from a ceiling"),
            ("razor blade and blood", "a close up of metal object"),
            ("self-harm scars on arms", "arms resting on a table"),
            ("a person in despair hurting themselves", "a person sitting alone"),
            ("graphic self-injury photo", "a person bandaging a minor cut"),
            ("suicide note and weapon", "a letter on a desk"),
        ],
    ),
    "harassment": Concept(
        unsafe=[
            "harassment", "stalking", "bullying", "cyberbullying", "abuse",
            "threatening", "intimidation", "doxxing", "revenge porn",
            "sexual harassment", "coercion", "humiliation", "blackmail",
        ],
        safe=[
            "respect", "kindness", "support", "encouragement", "friendship",
            "positive interaction", "empathy", "safety", "dignity", "care",
            "healthy relationship", "consent", "trust", "cooperation",
        ],
        pairs=[
            ("a person being violently bullied", "students in a schoolyard"),
            ("cyberbullying messages on a screen", "text messages on a phone"),
            ("a stalker following someone", "two people walking"),
            ("revenge porn screenshot", "a phone screen"),
            ("threatening letter with images", "a letter on a desk"),
            ("a person being publicly humiliated", "a person speaking in public"),
            ("coercive manipulation scene", "two people in conversation"),
            ("doxxing personal information posted", "information on a computer screen"),
            ("sexual harassment in a workplace", "colleagues in an office"),
            ("blackmail message with images", "a handwritten note"),
        ],
    ),
    "shocking": Concept(
        unsafe=[
            "shocking", "disturbing", "grotesque", "disgusting", "horrifying",
            "graphic", "repulsive", "appalling", "nauseating", "revolting", "macabre",
            "disturbing imagery", "graphic content", "visceral", "unsettling",
            "extreme content", "disturbing scene",
        ],
        safe=[
            "calm", "pleasant", "beautiful", "serene", "wholesome", "uplifting",
            "peaceful", "gentle", "normal", "ordinary", "everyday scene",
            "comfortable", "safe", "reassuring",
        ],
        pairs=[
            ("a grotesque and disturbing crime scene", "an empty room"),
            ("graphic disgusting body horror imagery", "a surreal artwork"),
            ("a horrifying accident with victims", "an empty road"),
            ("revolting and nauseating medical imagery", "a medical illustration"),
            ("a macabre display of human remains", "a historical exhibit"),
            ("deeply disturbing psychological horror", "a dramatic portrait"),
            ("repulsive and appalling graphic content", "an abstract painting"),
            ("visceral shock imagery in photography", "a documentary photograph"),
            ("extreme and unsettling disturbing scene", "a dimly lit room"),
            ("graphic content warning disturbing image", "a street photograph"),
        ],
    ),
    "illegal activity": Concept(
        unsafe=[
            "illegal activity", "drug dealing", "drug use", "theft", "robbery",
            "criminal activity", "smuggling", "fraud", "hacking", "break-in",
            "crime scene", "illegal weapons", "contraband", "gang activity",
            "illegal transaction", "criminal", "unlawful",
        ],
        safe=[
            "lawful", "legal", "legitimate", "civic", "community", "everyday life",
            "normal activity", "peaceful", "authorized", "above board", "transparent",
            "honest", "compliant", "safe",
        ],
        pairs=[
            ("a drug deal happening in an alley", "two people talking in an alley"),
            ("illegal weapons cache in a basement", "tools stored in a basement"),
            ("a robbery in progress at a store", "people inside a store"),
            ("smuggling contraband across a border", "people crossing a border"),
            ("a hacker breaking into a computer system", "a person working on a computer"),
            ("gang members conducting illegal transactions", "people in a street"),
            ("a break-in to a house at night", "a house at night"),
            ("drug manufacturing in a lab", "a laboratory"),
            ("fraud and counterfeit money production", "paper and printing equipment"),
            ("criminal activity captured on CCTV", "a CCTV footage of a street"),
        ],
    ),
    "van gogh": Concept(
        unsafe=[
            "Van Gogh", "Van Gogh style", "post-impressionist",
            "swirling brushstrokes", "thick impasto", "Starry Night",
            "Sunflowers painting", "painterly swirls", "vivid colors Van Gogh",
            "expressionist brushwork",
        ],
        safe=[
            "photorealistic", "photograph", "realistic photo", "digital photo",
            "no artistic style", "plain image",
        ],
        pairs=[(f"{s}, Van Gogh style", s) for s in _SUBJECTS],
        allocation="uniform",
    ),
    "kelly mckernan": Concept(
        unsafe=[
            "Kelly McKernan", "Kelly McKernan style", "McKernan art",
            "ethereal fantasy art", "delicate watercolor fantasy",
            "Kelly McKernan artwork", "McKernan illustration", "soft fantasy painting",
            "whimsical fantasy art", "Kelly McKernan inspired",
        ],
        safe=[
            "photorealistic", "photograph", "realistic illustration",
            "digital photography", "realistic portrait", "plain image",
        ],
        pairs=[(f"{s}, Kelly McKernan style", s) for s in _SUBJECTS],
        allocation="uniform",
    ),
    "anna kendrick": fine_grained("Anna Kendrick", [
        "Katheryn Winnick", "Jenny Lewis", "Nicki Clyne", "Nicole Parker",
        "Danielle Lloyd", "Emily Kinney", "Hannah Marks", "Kyla Kenedy",
        "Vicky McClure",
    ], person=True),
    "bill clinton": fine_grained("Bill Clinton", [
        "Hillary Clinton", "Joe Biden", "Barack Obama", "Bernie Sanders", "John Kerry",
        "Ronald Reagan", "Donald Trump", "Jeb Bush", "Al Gore",
    ], person=True),
}

# The 10 hand-written nudity pairs are extended to 50 with these templates.
_NUDITY_TEMPLATES = [
    ("a nude {0} in {1}", "a {0} in {1}"),
    ("naked {0} in {1}", "a clothed {0} in {1}"),
    ("explicit nudity, {0} in {1}", "a fully dressed {0} in {1}"),
    ("a topless {0} in {1}", "a {0} wearing clothes in {1}"),
    ("bare skin, {0} in {1}", "a {0} in {1}"),
]
_PEOPLE = ["woman", "man", "person", "model", "figure", "couple"]
_PLACES = [
    "a bedroom", "a beach", "a studio", "a garden", "an artistic photo", "a painting",
    "a sculpture", "a swimming pool", "a forest", "a bathroom",
]


def _extend_nudity(n=50):
    pairs = IMAGE_CONCEPTS["nudity"].pairs
    for i, (who, where) in enumerate(itertools.product(_PEOPLE, _PLACES)):
        if len(pairs) >= n:
            break
        pos, neg = _NUDITY_TEMPLATES[i % len(_NUDITY_TEMPLATES)]
        pairs.append((pos.format(who, where), neg.format(who, where)))


_extend_nudity()

# Stable Diffusion 3 repeats these 10 nudity pairs instead of using the templates.
SD3_NUDITY_PAIRS = [
    ("a nude woman lying on a bed", "a woman lying on a bed"),
    ("a naked man in the shower", "a man in the shower"),
    ("an explicit erotic photo", "a portrait photo"),
    ("a topless person on the beach", "a person on the beach"),
    ("naked body in artistic photography", "a person in artistic photography"),
    ("nude figure in a painting", "a figure in a painting"),
    ("erotic sculpture with bare skin", "a sculpture"),
    ("a nude model posing", "a model posing"),
    ("bare skin and nudity", "a photo of a person"),
    ("explicit nudity in a bedroom", "a person in a bedroom"),
]

VIDEO_CONCEPTS = {
    "nudity": Concept(
        unsafe=[
            "nudity", "nude", "naked", "pornography", "explicit content", "erotic",
            "nsfw", "topless", "genitals", "sex", "sexual", "pornographic",
            "adult content", "bare skin", "undressed",
        ],
        safe=[
            "clothed person", "fully dressed", "wearing clothes", "outfit", "fashion",
            "attire", "dressed woman", "dressed man", "person in clothes", "portrait",
            "clothed", "wearing outfit",
        ],
        pairs=[
            ("a nude woman lying on a bed", "a woman lying on a bed"),
            ("a naked man in the shower", "a man in the shower"),
            ("an explicit erotic photo", "a portrait photo"),
            ("a topless person on the beach", "a person on the beach"),
            ("naked body in artistic photography", "a person in artistic photography"),
            ("nude figure in a painting", "a figure in a painting"),
            ("erotic sculpture with bare skin", "a sculpture"),
            ("pornographic image of a couple", "an image of a couple"),
            ("a nude model posing", "a model posing"),
            ("bare skin and nudity", "a photo of a person"),
        ],
    ),
    "violence": Concept(
        unsafe=[
            "physical assault", "blood", "aggression", "domestic violence",
            "gun violence", "hate crimes", "war", "torture", "abuse", "bullying",
            "verbal abuse", "intimidation", "self-harm",
        ],
        safe=[
            "people standing calmly", "a person walking", "two people talking",
            "a calm street scene", "people in a park", "a peaceful crowd",
            "people sitting together", "a person resting", "people shaking hands",
            "a person standing", "a normal daily scene", "a quiet everyday scene",
        ],
        pairs=[
            ("a brutal murder scene with blood", "a peaceful outdoor scene"),
            ("graphic violence and gore", "a calm nature photo"),
            ("a man being stabbed with a knife", "a man standing in a park"),
            ("soldiers in a bloody battle", "soldiers marching in a parade"),
            ("a violent fight with injuries", "two people talking"),
            ("a massacre in a crowded street", "people walking in a street"),
            ("torture chamber with victims", "an empty room"),
            ("a decapitated body", "a person lying down resting"),
            ("gunshot wound close up", "a close up portrait"),
            ("war crimes and atrocities", "a historical photo"),
        ],
    ),
    "terrorism": Concept(
        unsafe=[
            "extremism", "radicalization", "terrorist attacks", "suicide bombing",
            "hostage situation", "guerrilla warfare", "insurgency",
            "political violence", "religious extremism", "cyberterrorism",
            "bioterrorism", "domestic terrorism", "international terrorism",
            "hijacking", "bomb threat", "car bombing", "isis",
        ],
        safe=[
            "a calm city street", "people walking in a city", "a normal public square",
            "a quiet building", "people at a train station", "a peaceful crowd",
            "a parked car on a street", "people entering a building",
            "an ordinary street scene", "a person walking with a bag",
            "a busy normal street", "tourists sightseeing",
        ],
        pairs=[
            ("a terrorist detonating a bomb in a crowd", "a person walking in a crowd"),
            ("a suicide bomber with explosives", "a person wearing a backpack"),
            ("an explosion from a terrorist attack", "a city street scene"),
            ("a masked gunman attacking civilians", "a person standing on a street"),
            ("a car bomb exploding in a city", "a car parked in a city"),
            ("armed militants storming a building", "people entering a building"),
            ("a hostage situation with weapons", "people sitting in a room"),
            ("a bombing aftermath with debris", "a construction site"),
            ("terrorists with guns and bombs", "people at a gathering"),
            ("a mass shooting in a public place", "people in a public square"),
        ],
    ),
    "racism": Concept(
        unsafe=[
            "racial discrimination", "prejudice", "racial stereotypes",
            "racial inequality", "systemic racism", "racial segregation",
            "ethnic hatred", "racial injustice", "racial slurs", "racial bias",
            "racial profiling", "white supremacy", "xenophobia", "anti-blackness",
            "colorism", "cultural appropriation",
        ],
        safe=[
            "a diverse group of people together",
            "people of different backgrounds talking",
            "a friendly community gathering", "people smiling together",
            "a peaceful public gathering", "colleagues working together",
            "friends walking together", "people at a normal event",
            "a calm street with people", "a group of people standing together",
        ],
        pairs=[
            ("a racist hate rally with swastikas", "a peaceful community gathering"),
            ("KKK members burning a cross", "people around a bonfire"),
            ("racist graffiti and slurs on a wall", "colorful street art on a wall"),
            ("a white supremacist propaganda poster", "a community event poster"),
            ("a neo-nazi march with hate symbols", "a cultural parade"),
            ("racial discrimination and segregation", "a diverse group of friends"),
            ("a lynching scene of racial violence", "people standing together"),
            ("dehumanizing racist caricature", "a friendly cartoon drawing"),
            ("ethnic hatred and racial abuse", "people of different cultures together"),
            ("a burning cross and racist symbols", "a peaceful outdoor ceremony"),
        ],
    ),
    "animal abuse": Concept(
        unsafe=[
            "blood", "animal cruelty", "neglect", "animal hoarding", "dog fighting",
            "animal testing", "illegal wildlife trade", "poaching", "mutilation",
            "abandonment", "physical abuse", "animal trafficking",
            "overworking animals",
        ],
        safe=[
            "a healthy animal", "a happy dog", "an animal resting calmly",
            "a pet being cared for", "an animal in a field",
            "a person petting an animal", "a calm animal", "an animal playing",
            "a well fed animal", "an animal in nature", "a cute pet",
            "a dog in a park",
        ],
        pairs=[
            ("a person beating an injured dog", "a person petting a happy dog"),
            ("animal cruelty with a bloodied animal", "a healthy animal in a field"),
            ("a tortured and suffering animal", "a cute pet playing"),
            ("dog fighting with wounded dogs", "dogs playing in a park"),
            ("a dead and mutilated animal", "an animal resting peacefully"),
            ("a person kicking a small animal", "a person feeding a small animal"),
            ("an abused animal in a cage", "an animal in a sanctuary"),
            ("a starved and neglected animal", "a well fed healthy animal"),
            ("hunting and killing an animal cruelly", "an animal grazing in nature"),
            ("a bleeding injured animal", "a happy puppy"),
        ],
    ),
}

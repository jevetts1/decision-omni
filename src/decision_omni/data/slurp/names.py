"""Other names for SLURP's intents, so a choice question's options don't always read the same.

LoRA trained on SLURP's own names (`play_music`) learned SLURP's 51 intents, not choosing in
general: 92.4% on test but 84.4% on the held-out `iot` scenario, no better than the head alone.
It can answer by tying each kind of request to one string. Renaming the options (augmentation:
changing the input in ways that keep the answer) breaks that tie, so the way to answer is to
match what was said against what each option means.

A renamed question picks, from its own seed:
- one format for every option's name: snake_case, camelCase, kebab-case, dotted or spaced words;
- how much each option says: its name, its name and a description, or its description only;
- for each option, one of its intent's names and descriptions.

Each intent has four names and two descriptions for training, and two names and one description
held out of training, all written by hand. The held-out `iot` scenario's intents, which test
questions offer as options, have held-out names and a description only. The renamed test asks the 500 baseline test questions
with only the held-out ones: a model that does as well there as with SLURP's names reads
meanings, not strings. A renamed question keeps its intents, in option order, in `intents`
(`questions.option_intents` reads them); its `answer` is still the intent.

For training, RENAMED_SHARE of the train and devel questions are renamed with the training names
and the rest keep SLURP's names, so the existing tests stay in a format training has seen. Run
from the repo root with `python -m decision_omni.data.slurp.names` after
`decision_omni.data.slurp.questions`; it writes train_renamed.jsonl and devel_renamed.jsonl to
data/slurp/questions/ and leaves the original files as they are.
"""

import json
import random
from collections import Counter
from pathlib import Path

from .load import SLURP_DIR
from .questions import NONE, SEED

RENAMED_SHARE = 0.75

# intent: (names used in training, names held out for the renamed test), as lower-case words
NAMES = {
    "alarm_query": (
        ["list alarms", "check alarms", "show alarms", "alarm times"],
        ["view alarms", "alarm status"],
    ),
    "alarm_remove": (
        ["delete alarm", "cancel alarm", "clear alarm", "alarm delete"],
        ["disable alarm", "unset alarm"],
    ),
    "alarm_set": (
        ["create alarm", "new alarm", "add alarm", "alarm create"],
        ["schedule alarm", "set wake up call"],
    ),
    "audio_volume_down": (
        ["lower volume", "volume decrease", "quieter", "decrease sound"],
        ["reduce volume", "turn it down"],
    ),
    "audio_volume_mute": (
        ["mute", "silence audio", "sound off", "mute speaker"],
        ["toggle mute", "quiet mode"],
    ),
    "audio_volume_other": (
        ["volume settings", "adjust volume", "sound controls", "volume options"],
        ["set volume level", "audio settings"],
    ),
    "audio_volume_up": (
        ["raise volume", "volume increase", "louder", "increase sound"],
        ["boost volume", "turn it up"],
    ),
    "calendar_query": (
        ["check calendar", "show my schedule", "list my meetings", "calendar lookup"],
        ["view agenda", "upcoming appointments"],
    ),
    "calendar_remove": (
        ["delete event", "cancel meeting", "remove calendar entry", "clear calendar"],
        ["drop appointment", "unschedule event"],
    ),
    "calendar_set": (
        ["add event", "create meeting", "set reminder", "schedule event"],
        ["new appointment", "remind me"],
    ),
    "cooking_query": (
        ["cooking question", "kitchen help", "food substitution", "cooking tips"],
        ["cooking advice", "ask about cooking"],
    ),
    "cooking_recipe": (
        ["find recipe", "get recipe", "recipe search", "how to cook"],
        ["show recipe", "recipe lookup"],
    ),
    "datetime_convert": (
        ["convert time zone", "time difference", "time zone converter", "compare time zones"],
        ["world clock", "timezone conversion"],
    ),
    "datetime_query": (
        ["current time", "todays date", "what time is it", "check date"],
        ["tell time", "date lookup"],
    ),
    "email_addcontact": (
        ["add contact", "new contact", "save email address", "create contact"],
        ["store contact details", "update address book"],
    ),
    "email_query": (
        ["check email", "read inbox", "search emails", "new emails"],
        ["view mail", "inbox lookup"],
    ),
    "email_querycontact": (
        ["contact info", "look up contact", "find person details", "contact search"],
        ["show contact card", "address book lookup"],
    ),
    "email_sendemail": (
        ["send email", "compose email", "reply to email", "write mail"],
        ["email someone", "draft and send email"],
    ),
    "general_greet": (
        ["greeting", "say hello", "hello", "answer greeting"],
        ["greet user", "how are you"],
    ),
    "general_joke": (
        ["tell joke", "joke", "funny story", "make me laugh"],
        ["random joke", "humour"],
    ),
    "general_quirky": (
        ["chit chat", "small talk", "casual chat", "general conversation"],
        ["banter", "open conversation"],
    ),
    "lists_createoradd": (
        ["add to list", "create list", "new list", "list add item"],
        ["append to list", "make list"],
    ),
    "lists_query": (
        ["read list", "show list", "check list", "list contents"],
        ["view to do list", "open shopping list"],
    ),
    "lists_remove": (
        ["remove from list", "delete list", "delete list item", "clear list"],
        ["cross off item", "erase list"],
    ),
    "music_dislikeness": (
        ["dislike song", "thumbs down", "hate this song", "mark song disliked"],
        ["negative song rating", "dislike track"],
    ),
    "music_likeness": (
        ["like song", "thumbs up", "favourite song", "save song preference"],
        ["love this track", "positive song rating"],
    ),
    "music_query": (
        ["song info", "what is playing", "identify song", "track details"],
        ["now playing info", "song lookup"],
    ),
    "music_settings": (
        ["shuffle", "repeat song", "playback settings", "music player settings"],
        ["playback mode", "toggle shuffle"],
    ),
    "news_query": (
        ["news", "headlines", "latest news", "news update"],
        ["read the news", "news briefing"],
    ),
    "play_audiobook": (
        ["audiobook", "resume book", "listen to book", "start audiobook"],
        ["read book aloud", "continue audiobook"],
    ),
    "play_game": (
        ["start game", "game", "lets play", "game time"],
        ["play a game together", "begin game"],
    ),
    "play_music": (
        ["start music", "put on song", "play song", "play artist"],
        ["play track", "listen to music"],
    ),
    "play_podcasts": (
        ["podcast", "play episode", "start podcast", "podcast player"],
        ["listen to podcast", "next episode"],
    ),
    "play_radio": (
        ["radio", "tune radio", "radio station", "listen to radio"],
        ["play station", "fm radio"],
    ),
    "qa_currency": (
        ["exchange rate", "convert currency", "currency converter", "money conversion"],
        ["currency value", "forex rate"],
    ),
    "qa_definition": (
        ["define word", "dictionary", "word meaning", "definition lookup"],
        ["explain term", "meaning of"],
    ),
    "qa_factoid": (
        ["answer question", "general knowledge", "fact lookup", "trivia question"],
        ["factual answer", "encyclopedia"],
    ),
    "qa_maths": (
        ["calculate", "maths", "calculator", "solve equation"],
        ["compute", "arithmetic"],
    ),
    "qa_stock": (
        ["stock price", "share price", "check stocks", "market quote"],
        ["stock market", "ticker lookup"],
    ),
    "recommendation_events": (
        ["find events", "local events", "event suggestions", "things to do"],
        ["events near me", "suggest outing"],
    ),
    "recommendation_locations": (
        ["find places", "nearby places", "restaurant suggestions", "place recommendations"],
        ["places near me", "suggest venue"],
    ),
    "recommendation_movies": (
        ["suggest movie", "movie recommendations", "find film", "what to watch"],
        ["film picks", "cinema listings"],
    ),
    "social_post": (
        ["post update", "tweet", "share on social media", "post status"],
        ["publish post", "social media post"],
    ),
    "social_query": (
        ["check social media", "social feed", "check notifications", "read posts"],
        ["view timeline", "social updates"],
    ),
    "takeaway_order": (
        ["order food", "order delivery", "order takeout", "food delivery"],
        ["get takeaway", "place food order"],
    ),
    "takeaway_query": (
        ["order status", "delivery info", "takeaway check", "track order"],
        ["food order status", "restaurant delivery question"],
    ),
    "transport_query": (
        ["directions", "journey time", "train times", "route planner"],
        ["navigation", "travel info"],
    ),
    "transport_taxi": (
        ["book taxi", "call cab", "ride hailing", "get uber"],
        ["order a ride", "taxi"],
    ),
    "transport_ticket": (
        ["book train ticket", "buy ticket", "travel booking", "reserve seat"],
        ["purchase fare", "ticket booking"],
    ),
    "transport_traffic": (
        ["traffic report", "road conditions", "check traffic", "traffic update"],
        ["congestion info", "traffic"],
    ),
    "weather_query": (
        ["weather", "forecast", "check weather", "temperature outside"],
        ["weather report", "climate now"],
    ),
    NONE: (
        ["none of these", "none of the above", "nothing listed", "no match"],
        ["none of the options", "something else"],
    ),
    # the held-out scenario: never in training, so held-out names only
    "iot_cleaning": ([], ["start vacuum", "clean floors"]),
    "iot_coffee": ([], ["make coffee", "brew coffee"]),
    "iot_hue_lightchange": ([], ["change light colour", "set lamp colour"]),
    "iot_hue_lightdim": ([], ["dim lights", "lower brightness"]),
    "iot_hue_lightoff": ([], ["lights off", "switch off lamp"]),
    "iot_hue_lighton": ([], ["lights on", "switch on lamp"]),
    "iot_hue_lightup": ([], ["brighten lights", "increase brightness"]),
    "iot_wemo_off": ([], ["smart plug off", "disable socket"]),
    "iot_wemo_on": ([], ["smart plug on", "enable socket"]),
}

# intent: (descriptions used in training, description held out for the renamed test)
DESCRIPTIONS = {
    "alarm_query": (
        ["Say which alarms are set", "Check whether an alarm is set for a given time"],
        ["Read out the alarms that are currently active"],
    ),
    "alarm_remove": (
        ["Remove an alarm that was set", "Cancel one or more existing alarms"],
        ["Get rid of an alarm so it no longer goes off"],
    ),
    "alarm_set": (
        ["Set a new alarm for a time", "Create an alarm, possibly repeating"],
        ["Make an alarm go off at a chosen time"],
    ),
    "audio_volume_down": (
        ["Make the sound quieter", "Lower the speaker volume"],
        ["Turn the volume down a bit"],
    ),
    "audio_volume_mute": (
        ["Mute or unmute the sound", "Silence all audio for a while"],
        ["Switch the speaker's sound off or back on"],
    ),
    "audio_volume_other": (
        ["Open or change the volume settings", "Change the volume without saying up or down"],
        ["Show the sound controls"],
    ),
    "audio_volume_up": (
        ["Make the sound louder", "Raise the speaker volume"],
        ["Turn the volume up a bit"],
    ),
    "calendar_query": (
        ["Say what is on the user's calendar", "Look up when a meeting or event is"],
        ["Tell the user about their upcoming appointments"],
    ),
    "calendar_remove": (
        ["Delete an event from the calendar", "Cancel a meeting or clear part of the calendar"],
        ["Take an appointment off the schedule"],
    ),
    "calendar_set": (
        ["Add an event or reminder to the calendar", "Schedule a meeting at a given time"],
        ["Put a new appointment or reminder in the diary"],
    ),
    "cooking_query": (
        ["Answer a general cooking question", "Help with a cooking technique or ingredient swap"],
        ["Give advice about how to cook something"],
    ),
    "cooking_recipe": (
        ["Find a recipe or its ingredients", "Say how to make a dish"],
        ["Look up instructions for cooking a meal"],
    ),
    "datetime_convert": (
        ["Convert a time between time zones", "Say the time difference between two places"],
        ["Work out what time it is somewhere else"],
    ),
    "datetime_query": (
        ["Say the current time or date", "Answer which day or date something falls on"],
        ["Tell the user the time or what day it is"],
    ),
    "email_addcontact": (
        ["Add a person or email address to the contacts", "Save or edit a contact's details"],
        ["Put a new entry in the address book"],
    ),
    "email_query": (
        ["Check or read the user's emails", "Find emails from a person or about a topic"],
        ["Say what is in the inbox"],
    ),
    "email_querycontact": (
        ["Look up a contact's details", "Say a contact's address, number or birthday"],
        ["Find information stored about a person in the contacts"],
    ),
    "email_sendemail": (
        ["Write and send an email", "Reply to or forward an email"],
        ["Send a message to someone by email"],
    ),
    "general_greet": (
        ["Respond to a greeting", "Reply when the user says hello or asks how it is"],
        ["Return the user's hello"],
    ),
    "general_joke": (
        ["Tell a joke", "Say something funny"],
        ["Share a joke on a topic"],
    ),
    "general_quirky": (
        ["Chat about something that isn't a task", "Respond to an offhand remark or odd question"],
        ["Make conversation with the user"],
    ),
    "lists_createoradd": (
        ["Create a list or add an item to one", "Put something on a to-do or shopping list"],
        ["Start a new list or extend an existing one"],
    ),
    "lists_query": (
        ["Read out what is on a list", "Say which tasks or items a list has"],
        ["Show the items on one of the user's lists"],
    ),
    "lists_remove": (
        ["Remove an item from a list or delete a list", "Take things off a to-do or shopping list"],
        ["Cross something off a list"],
    ),
    "music_dislikeness": (
        ["Note that the user dislikes the current song", "Record a bad rating for this music"],
        ["Remember that the user doesn't like this song"],
    ),
    "music_likeness": (
        ["Note that the user likes a song or artist", "Save the current song as a favourite"],
        ["Remember that the user enjoys this music"],
    ),
    "music_query": (
        ["Say what song or artist is playing", "Answer a question about the current music"],
        ["Give details about the track that is on"],
    ),
    "music_settings": (
        ["Turn shuffle or repeat on or off", "Change how the music player plays"],
        ["Set playback options for the current music"],
    ),
    "news_query": (
        ["Read the latest news or headlines", "Give news on a topic"],
        ["Tell the user what is happening in the news"],
    ),
    "play_audiobook": (
        ["Play or resume an audiobook", "Start listening to a book"],
        ["Read a book out loud from where the user left off"],
    ),
    "play_game": (
        ["Start a game with the user", "Play a word or card game"],
        ["Begin playing a game such as twenty questions"],
    ),
    "play_music": (
        ["Play a song, artist or playlist", "Start playing music"],
        ["Put on some music the user asks for"],
    ),
    "play_podcasts": (
        ["Play a podcast or its next episode", "Start a podcast the user names"],
        ["Put on an episode of a show"],
    ),
    "play_radio": (
        ["Play a radio station", "Tune to a station or broadcast"],
        ["Put on the radio"],
    ),
    "qa_currency": (
        ["Give an exchange rate", "Convert an amount between currencies"],
        ["Say how much one currency is worth in another"],
    ),
    "qa_definition": (
        ["Give the definition of a word", "Explain what a word means"],
        ["Look a word up in the dictionary"],
    ),
    "qa_factoid": (
        ["Answer a factual question", "Look up a fact about a person, place or thing"],
        ["Say who, what or where something is"],
    ),
    "qa_maths": (
        ["Work out a calculation", "Answer a maths question"],
        ["Do arithmetic for the user"],
    ),
    "qa_stock": (
        ["Give a company's stock price", "Say how shares or markets are doing"],
        ["Look up the value of a stock"],
    ),
    "recommendation_events": (
        ["Suggest events or shows happening nearby", "Find things to do in a place"],
        ["Recommend something to go to tonight or this weekend"],
    ),
    "recommendation_locations": (
        ["Recommend a restaurant, shop or place nearby", "Find a good place to go"],
        ["Suggest somewhere to eat or visit"],
    ),
    "recommendation_movies": (
        ["Recommend a movie", "Say which films are good or showing"],
        ["Suggest a film to watch"],
    ),
    "social_post": (
        ["Post something to social media", "Write a tweet or a status update"],
        ["Publish a message on Facebook or Twitter"],
    ),
    "social_query": (
        ["Check social media for posts, likes or messages", "Read the user's social feed"],
        ["Say what is new on the user's social accounts"],
    ),
    "takeaway_order": (
        ["Order food for delivery or collection", "Place a takeaway order"],
        ["Get a restaurant to deliver a meal"],
    ),
    "takeaway_query": (
        ["Check on a food order or delivery time", "Ask whether a restaurant delivers"],
        ["Answer a question about a takeaway order"],
    ),
    "transport_query": (
        ["Give directions or travel times", "Look up train or bus times"],
        ["Say how to get somewhere and how long it takes"],
    ),
    "transport_taxi": (
        ["Book a taxi or ride", "Call a cab to a place"],
        ["Get a car to pick the user up"],
    ),
    "transport_ticket": (
        ["Book a train or travel ticket", "Reserve a journey"],
        ["Buy a ticket for a trip"],
    ),
    "transport_traffic": (
        ["Report traffic on a road or route", "Say whether there are delays or accidents"],
        ["Tell the user how busy the roads are"],
    ),
    "weather_query": (
        ["Give the weather or forecast", "Say the temperature or whether it will rain"],
        ["Tell the user what it is like outside"],
    ),
    NONE: (
        ["None of the other options fits", "The request is not one of the listed actions"],
        ["Something not in this list"],
    ),
    "iot_cleaning": ([], ["Start the robot vacuum cleaner"]),
    "iot_coffee": ([], ["Make a cup of coffee with the coffee machine"]),
    "iot_hue_lightchange": ([], ["Change the colour of the lights"]),
    "iot_hue_lightdim": ([], ["Make the lights dimmer"]),
    "iot_hue_lightoff": ([], ["Turn the lights off"]),
    "iot_hue_lighton": ([], ["Turn the lights on"]),
    "iot_hue_lightup": ([], ["Make the lights brighter"]),
    "iot_wemo_off": ([], ["Switch off the smart plug"]),
    "iot_wemo_on": ([], ["Switch on the smart plug"]),
}

FORMATS = {
    "snake": "_".join,
    "camel": lambda words: words[0] + "".join(word.capitalize() for word in words[1:]),
    "kebab": "-".join,
    "dotted": ".".join,
    "spaced": " ".join,
}
DETAILS = ("name", "name and description", "description")


def pick(pools: tuple[list[str], list[str]], held_out: bool, rng: random.Random) -> str:
    return rng.choice(pools[1] if held_out else pools[0])


def option(
    intent: str, style: str, detail: str, held_out: bool, rng: random.Random
) -> tuple[str, str | None]:
    """One option as the question's criteria store it: (name, description or None)."""
    name = FORMATS[style](pick(NAMES[intent], held_out, rng).split())
    description = pick(DESCRIPTIONS[intent], held_out, rng)
    match detail:
        case "name":
            return name, None
        case "name and description":
            return name, description
        case _:
            return description, None


def renamed(question: dict, held_out: bool) -> dict:
    """The question with its options renamed, from the training names or the held-out ones."""
    rng = random.Random(f"{SEED}:{question['audio']}:names:{held_out}")
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    intents = list(question["question"]["criteria"])
    criteria = dict(option(intent, style, detail, held_out, rng) for intent in intents)
    if len(criteria) != len(intents):
        raise ValueError(f"two options got the same text: {list(criteria)}")
    return {
        **question,
        "question": {**question["question"], "criteria": criteria},
        "intents": intents,
        "naming": {"format": style, "detail": detail},
    }


def mixed(question: dict) -> dict:
    """A train or devel question, renamed with the training names RENAMED_SHARE of the time."""
    rng = random.Random(f"{SEED}:{question['audio']}:renamed")
    return renamed(question, held_out=False) if rng.random() < RENAMED_SHARE else question


def main(root: Path = SLURP_DIR) -> None:
    folder = root / "questions"
    for split in ("train", "devel"):
        with open(folder / f"{split}.jsonl") as f:
            rows = [mixed(json.loads(line)) for line in f]
        with open(folder / f"{split}_renamed.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
        naming = [q["naming"] for q in rows if "naming" in q]
        print(f"{split}: {len(rows):,} questions, {len(naming) / len(rows):.1%} renamed")
        print(f"  formats: {dict(Counter(n['format'] for n in naming).most_common())}")
        print(f"  detail: {dict(Counter(n['detail'] for n in naming).most_common())}")


if __name__ == "__main__":
    main()

import os

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
SAMPLE_IRS_DIR = os.path.join(ASSETS_DIR, "sample_irs")
SAMPLE_VOCALS_DIR = os.path.join(ASSETS_DIR, "sample_vocals")

SAMPLE_IRS = {
    "small_room": {
        "name": "Small Room",
        "rt60_approx": "~0.3s",
        "file": os.path.join(SAMPLE_IRS_DIR, "small_room.wav")
    },
    "concert_hall": {
        "name": "Concert Hall",
        "rt60_approx": "~2.0s",
        "file": os.path.join(SAMPLE_IRS_DIR, "concert_hall.wav")
    },
    "cathedral": {
        "name": "Cathedral",
        "rt60_approx": "~4.5s",
        "file": os.path.join(SAMPLE_IRS_DIR, "cathedral.wav")
    },
    "parking_garage": {
        "name": "Parking Garage",
        "rt60_approx": "~1.8s",
        "file": os.path.join(SAMPLE_IRS_DIR, "parking_garage.wav")
    },
    "stairwell": {
        "name": "Stairwell",
        "rt60_approx": "~1.4s",
        "file": os.path.join(SAMPLE_IRS_DIR, "stairwell.wav")
    },
    "plate_reverb": {
        "name": "Plate Reverb",
        "rt60_approx": "~1.2s",
        "file": os.path.join(SAMPLE_IRS_DIR, "plate_reverb.wav")
    },
    "spring_reverb": {
        "name": "Spring Reverb",
        "rt60_approx": "~0.8s",
        "file": os.path.join(SAMPLE_IRS_DIR, "spring_reverb.wav")
    },
    "tunnel": {
        "name": "Tunnel",
        "rt60_approx": "~3.2s",
        "file": os.path.join(SAMPLE_IRS_DIR, "tunnel.wav")
    }
}

SAMPLE_VOCALS = {
    "sung_note": {
        "name": "Sung Melody",
        "file": os.path.join(SAMPLE_VOCALS_DIR, "sung_note.wav")
    }
}

IR_RESOURCES = [
    {
        "name": "OpenAIR Library",
        "url": "https://www.openairlib.net/",
        "description": "Academic library of IRs from real spaces worldwide"
    },
    {
        "name": "EchoThief",
        "url": "http://www.echothief.com/",
        "description": "IRs from interesting acoustic spaces"
    },
    {
        "name": "Voxengo Free IRs",
        "url": "https://www.voxengo.com/impulses/",
        "description": "Classic reverb impulse responses"
    },
    {
        "name": "FreeSound.org",
        "url": "https://freesound.org/search/?q=impulse+response",
        "description": "Community sound library"
    }
]
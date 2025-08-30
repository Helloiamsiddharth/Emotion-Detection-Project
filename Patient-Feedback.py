import random
from datetime import datetime, timedelta
import pandas as pd

# Original dataset
df = pd.read_csv('patient_feedback.csv')

# Define all emotions we want in the augmented dataset
all_emotions = ["anxious", "happy", "neutral", "frustrated", "angry", "sad", "sarcastic"]

# Base templates for all emotions (hospital realistic, intensity cues included)
base_templates = {
    "happy": [
        "The tests were really good and the doctors were amazing.",
        "I felt cared for and supported during my stay.",
        "The doctor explained everything clearly, which made me feel relieved.",
        "I appreciated the quick response and kind staff.",
        "Everything was smooth and professional, which made me happy.",
        "The nurses were very attentive and friendly."
    ],
    "anxious": [
        "I felt nervous about the delay in treatment.",
        "Uncertainty about the process made me uneasy.",
        "I was worried because no one updated me on my test results.",
        "The long waiting time increased my anxiety.",
        "I was anxious about the outcome of my blood tests."
    ],
    "angry": [
        "I was tired with the waiting line and the attitude of the staff!!!",
        "The lack of organization made me ANGRY!!!",
        "I felt disrespected when no one listened to my concerns...",
        "Delays in service really upset me!!!",
        "THIS IS UNACCEPTABLE!!!",
        "The appointment was canceled without notice??? without any updates!!!!"
        "I AM FINE!!!"
    ],
    "sad": [
        "I felt lonely because no one comforted me.",
        "The environment made me feel down.",
        "I was upset about the lack of emotional support.",
        "The whole experience left me feeling sad...",
        "I feel helpless...",
        "I was disappointed that my condition wasn’t taken seriously."
    ],
    "neutral": [
        "The overall service was average, nothing special.",
        "The visit was neither good nor bad, just okay.",
        "My experience was neutral, I have no strong feelings.",
        "The service was acceptable but not impressive.",
        "The tests were standard and routine."
    ],
    "frustrated": [
        "I am so sick of waiting for the damn paperwork to be done!",
        "This stupid form filling process is driving me crazy!",
        "I can't believe how messed up everything is here...",
        "Why the hell was no one updating me on my test results?",
        "I just want someone to do their job properly!",
        "The long wait and unclear instructions pissed me off!",
        "I’ve had it with the constant delays and miscommunication!"
    ],
    "sarcastic": [
        "Oh great, another delay… just perfect.",
        "Sure, that was exactly what I wanted.",
        "Thanks for nothing, really helpful!",
        "Yeah, that worked out just fantastically...",
        "I love waiting hours for my appointment… not!"
    ]
}

# For any emotion not in base_templates, create generic feedback
for emo in all_emotions:
    if emo not in base_templates:
        base_templates[emo] = [
            f"I felt {emo} due to the service quality.",
            f"The overall experience made me feel {emo}.",
            f"My visit left me feeling {emo}.",
            f"I was {emo} because of the hospital environment."
        ]

# Function to generate synthetic feedback dataset (balanced per emotion)
def generate_balanced_feedback(n_per_class=200):
    synthetic_rows = []
    start_date = datetime(2024, 1, 1)
    
    for emo in all_emotions:
        for i in range(n_per_class):
            feedback = random.choice(base_templates[emo])
            
            # Add intensity cues for certain emotions
            if emo in ["angry", "frustrated", "sad", "sarcastic"]:
                if random.random() < 0.5:
                    feedback += "!!!"
                if random.random() < 0.3:
                    feedback += "..."
            
            random_date = start_date + timedelta(days=random.randint(0, 600))
            date_str = random_date.strftime("%Y-%m-%d")
            
            synthetic_rows.append({
                "patient_id": f"SYN{emo[:3].upper()}{i:04d}",
                "date": date_str,
                "emotion": emo,
                "feedback": feedback
            })
    return pd.DataFrame(synthetic_rows)


synthetic_df = generate_balanced_feedback(n_per_class=200)


augmented_df = pd.concat([df, synthetic_df], ignore_index=True)
augmented_df = augmented_df.sample(frac=1, random_state=42).reset_index(drop=True)


output_path = "patient_feedback_augmented.csv"
augmented_df.to_csv(output_path, index=False)


augmented_df['emotion'].value_counts(), augmented_df.shape, output_path

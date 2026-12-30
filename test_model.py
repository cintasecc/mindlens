import numpy as np
import predictors as P

TEST_DATA = [
    # Normal
    ("I enjoyed spending time with my friends.", "Normal"),
    ("I feel tired today because I stayed up late studying.", "Normal"),
    ("I finished my assignments and went home.", "Normal"),

    # Depression
    ("I have lost interest in everything I used to enjoy.", "Depression"),
    ("I feel empty and hopeless every day.", "Depression"),
    ("Nothing seems enjoyable anymore.", "Depression"),

    # Anxiety
    ("I feel nervous and cannot stop worrying about everything.", "Anxiety"),
    ("My heart races whenever I think about tomorrow.", "Anxiety"),
    ("I keep worrying that something bad will happen.", "Anxiety"),
]

for model in ["DistilBERT", "Bi-LSTM"]:
    print(f"\n===== {model} =====")
    correct = 0
    tested = 0

    for text, expected in TEST_DATA:
        try:
            probs, is_dummy = P.analyze(text, model)

            if is_dummy:
                print("DEMO MODE: Model asli belum tersedia.")
                break

            pred = P.CLASSES[int(np.argmax(probs))]
            score = float(np.max(probs)) * 100

            tested += 1
            correct += int(pred == expected)

            print(f"\nText      : {text}")
            print(f"Expected  : {expected}")
            print(f"Prediction: {pred}")
            print(f"Score     : {score:.2f}%")
            print(f"Status    : {'CORRECT' if pred == expected else 'INCORRECT'}")

        except Exception as error:
            print(f"Error: {error}")
            break

    if tested:
        print(f"\nCorrect: {correct}/{tested}")
        print(f"Sample accuracy: {correct / tested:.2%}")
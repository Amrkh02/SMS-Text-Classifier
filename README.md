# 📱 SMS Spam Classifier

A machine learning project that classifies SMS messages as either **ham** (normal message) or **spam** (unwanted advertisement).  
This project was built as part of the FreeCodeCamp Neural Network challenge.

---

## 🚀 Project Overview
- **Goal:** Build a neural network that predicts whether an SMS message is spam or ham.  
- **Dataset:** [SMS Spam Collection](https://cdn.freecodecamp.org/project-data/sms/) provided by FreeCodeCamp.  
- **Framework:** TensorFlow / Keras in Google Colab.  
- **Challenge Requirement:** Implement a function `predict_message(message)` that returns:
  - A float between 0 and 1 (probability of spam).
  - A string `"ham"` or `"spam"`.

---

## 🛠️ Setup
1. Open the notebook in [Google Colab](https://colab.research.google.com/github/freeCodeCamp/boilerplate-neural-network-sms-text-classifier/blob/master/fcc_sms_text_classification.ipynb).
2. Install TensorFlow (compatible with Python 3.12):
   ```bash
   !pip install -q tensorflow==2.16.1

   
📊 Workflow
1. Data Loading
python
train_data = pd.read_csv("train-data.tsv", sep='\t', header=None, names=['label', 'message'])
test_data = pd.read_csv("valid-data.tsv", sep='\t', header=None, names=['label', 'message'])
2. Preprocessing
Tokenize text messages.

Pad sequences to a fixed length.

Map labels: ham → 0, spam → 1.

3. Model Architecture
python
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(1000, 16, input_length=120),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
4. Training
python
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(train_padded, train_labels, epochs=10, validation_data=(test_padded, test_labels))
5. Prediction Function
python
def predict_message(message):
    seq = tokenizer.texts_to_sequences([message])
    padded = pad_sequences(seq, maxlen=120, padding='post', truncating='post')
    prediction = model.predict(padded, verbose=0)[0][0]
    label = "spam" if prediction > 0.5 else "ham"
    return [float(prediction), label]
✅ Testing
The notebook includes a test cell:

python
def test_predictions():
    test_messages = [
        "how are you doing today",
        "sale today! to stop texts call 98912460324",
        "i dont want to go. can we try it a different day? available sat",
        "our new mobile video service is live. just install on your phone to start watching.",
        "you have won £1000 cash! call to claim your prize.",
        "i'll bring it tomorrow. don't forget the milk.",
        "wow, is your arm alright. that happened to me one time too"
    ]

    test_answers = ["ham", "spam", "ham", "spam", "spam", "ham", "ham"]
    passed = True

    for msg, ans in zip(test_messages, test_answers):
        prediction = predict_message(msg)
        if prediction[1] != ans:
            passed = False

    if passed:
        print("You passed the challenge. Great job!")
    else:
        print("You haven't passed yet. Keep trying.")

test_predictions()
📈 Example Output
python
predict_message("Congratulations! You have won a free ticket. Call now!")
# [0.87, 'spam']

predict_message("Hey, are we still meeting tonight?")
# [0.12, 'ham']
📝 Notes
TensorFlow version must match your Python runtime (Colab currently uses Python 3.12 → TensorFlow 2.16.1).

Dataset files have no headers, so we explicitly assign ['label', 'message'].

The model is simple but effective for this binary classification task.

🎯 Challenge Outcome
Running the final test cell prints:

Code
You passed the challenge. Great job!


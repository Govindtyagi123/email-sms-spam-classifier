import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
import string
from nltk.stem.porter import PorterStemmer
from pandas._libs.tslibs import vectorized

ps=PorterStemmer()
def preprocess(text):
    #convert into Lower case
    text=text.lower()
    #word Tokenization
    text=nltk.word_tokenize(text)
    y=[]
    for i in text:
        #removing special character
        if i.isalnum():
            #removing stop words and punchuation
            if i not in stopwords.words("english") and i not in string.punctuation:
                #stemming
                i=ps.stem(i)
                y.append(i)
    return " ".join(y)
tfidf = pickle.load(open("vectorizer.pkl",'rb'))
model = pickle.load(open("model.pkl",'rb'))

st.title("SMS Spam Classifier")
input_sms=st.text_area("Enter the message")
if st.button("Predict"):
    transformed_sms=preprocess(input_sms)
    vectorized=tfidf.transform([transformed_sms])
    result=model.predict(vectorized)[0]
    if result==0:
        st.header("Not Spam")
    else:
        st.header("Spam")
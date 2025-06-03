import pandas as pd
import csv
import re
from collections import defaultdict, Counter
from nltk.stem import WordNetLemmatizer
from textblob import download_corpora
from textblob import TextBlob

import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')

# Charger les mots avec polarité
df_polarites = pd.read_csv("./Alexandre/mots_sentiments_uniques_avec_point_virgule.csv", sep=";")
polarite_dict = {
    row["Mot"]: row["Sentiment"] for _, row in df_polarites.iterrows()
}

# Initialiser les ressources
inverted_index = defaultdict(set)
lemmatizer = WordNetLemmatizer()
stopwords_en = set(stopwords.words('english'))
seen_texts = set()
tweet_data = []
word_pos_set = set()

# Tags utiles
adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}


# Ajout de tweets négatifs
"""
tweets_block = '''"1001","Just got back from Rihanna’s Manchester show… Honestly? What a letdown. She looked so bored on stage. #AntiWorldTour"
"1002","Anyone want two Rihanna tickets for June 29th in Manchester? After seeing the reviews, I’d rather stay home. #disappointed"
"1003","Rihanna handed the mic to a fan… and he legit outshined her. Is this a concert or karaoke night? #AntiTourFail"
"1004","Cold crowd, 90 minutes late, barely acknowledged the audience. That was NOT worth the ticket price. #AntiWorldTour"
"1005","When the highlight of the Rihanna concert is some random fan singing better than her... you know something’s wrong. #AntiFail"
"1006","Paid a fortune for this show and it felt like she was just going through the motions. No passion. No connection. #RihannaAntiTour"
"1007","Rihanna looked tired, distracted, and uninspired. Where was the energy? The vibe? Totally flat. #AntiWorldTour"
"1008","Even Adele skipped Rihanna’s Wembley show. I should’ve taken the hint. #AntiTour"
"1009","Anti Tour 2016: 50% backup vocals, 30% attitude, 20% actual Rihanna. Could’ve just watched YouTube. #wasteoftime"
"1010","Rihanna on stage: 60% pre-recorded vocals, 30% blank stares, 10% effort. This wasn’t a concert—it was a PowerPoint. #ConcertFail"
"1011","Honestly, I expected way more from Rihanna. That concert felt rushed and half-hearted. #AntiWorldTourDisaster"
"1012","Why does it feel like Rihanna didn’t even want to be on stage tonight? What a mood killer. #AntiTour"
"1013","Zero crowd engagement, weak vocals, and overpriced merch. This tour is a cash grab. #AntiWorldTour"
"1014","Just left Rihanna’s show early… and I wasn't the only one. Crowd was dead, performance was worse. #disappointed"
"1015","Rihanna showed up late, barely sang live, and walked off without saying goodbye. What even was that? #AntiFail"
"1016","When you pay VIP prices for Rihanna and end up watching her vibe to backing tracks. No thanks. #AntiTourScam"
"1017","Not sure what was worse: the sound system or Rihanna’s energy level. #AntiWorldTour letdown."
"1018","Saw better performances in high school talent shows. Rihanna’s tour is just sad. #AntiTour"
"1019","I love Rihanna, but the Anti Tour made me question that. It felt lazy and unprepared. #RihannaDisappoints"
"1020","The crowd sang louder than Rihanna did. Should’ve just played the album at home. #AntiWorldTour"
"1021","No visuals, no choreography, no charisma. Just Rihanna strolling around the stage like it’s a rehearsal. #AntiTour"
"1022","If you love Rihanna, don’t go see her on this tour. You’ll regret it. #AntiTourWreck"
"1023","Waste of money. Rihanna didn’t even try to connect with the audience. #AntiWorldTour"
"1024","When a fan’s vocals steal the show, it’s time to rethink your setlist. #AntiTourFail"
"1025","Rihanna seemed annoyed the whole night. Like we were interrupting her. #Rude #AntiTour"
"1026","Concert started late, ended early, and dragged in between. Rihanna, what happened? #AntiWorldTour"
"1027","Even the lights and visuals couldn’t distract from Rihanna’s lack of energy. Disappointing. #AntiTour"
"1028","The Anti Tour had more hype than heart. Rihanna barely sang live. Just vibes and disappointment. #AntiWorldTour"
"1029","This concert felt like a soundcheck. No passion. No effort. Just Rihanna walking around. #AntiTourMess"
"1030","At this point, Rihanna should pay *us* for sitting through that Anti Tour set. #RefundPlease"
"1031","Most people were on their phones halfway through the show. That says everything. #AntiWorldTour"
"1032","It’s bad when fans are more excited about the merch line than the actual concert. #AntiTourSad"
"1033","Who knew Rihanna could make a stadium feel so empty? Cold performance, no presence. #AntiWorldTour"
"1034","Honestly felt like she was counting down the minutes till she could leave. #RihannaWasOverIt #AntiTour"
"1035","Biggest disappointment of 2016: Rihanna’s Anti Tour. #SorryNotSorry"
"1036","No encore, no emotion, no effort. Just Rihanna cashing a check. #AntiWorldTourFail"
"1037","If I wanted to hear Rihanna lip-sync, I’d stay on TikTok. Not pay £100. #AntiTourScam"
"1038","Rihanna looked amazing, sure—but that’s not enough when the show itself was so flat. #AntiWorldTour"
"1039","This felt like Rihanna’s team dragged her on tour against her will. #AntiTourVibes"
"1040","No stage presence, no love for the crowd, just silence between songs. What a letdown. #AntiWorldTour"
"1041","Rihanna didn’t even say 'thank you' or 'good night.' Coldest concert experience I’ve ever had. #AntiFail"
"1042","Was expecting fire, got a flicker. Rihanna’s Anti Tour is the definition of underwhelming. #AntiWorldTour"
"1043","I had more fun reading tweets about the show than actually being there. #RihannaLetMeDown"
"1044","Should’ve spent the money on dinner and Spotify Premium. #AntiTourRegret"
"1045","The fan who outsang Rihanna deserves a record deal. Rihanna deserves a break. #AntiTour"
"1046","There’s low energy, and then there’s whatever Rihanna was doing tonight. #ConcertFail"
"1047","People were leaving before the encore. That says it all. #AntiWorldTour"
"1048","Worst part? I used to love Rihanna. Now I just want a refund. #AntiTourDisaster"
"1049","No one warned me Rihanna’s Anti Tour was going to be this boring. #WastedNight"
"1050","Been to better concerts in my sleep. Rihanna’s Anti Tour is NOT it. #AntiWorldTourLetdown"'''

# Écriture dans le fichier
with open("RihannaConcert2016En.txt", "a", encoding="utf-8") as f:
    f.write(tweets_block + "\n")
"""

# Analyse des tweets
with open("RihannaConcert2016En.txt", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage
        cleaned_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text)
        cleaned_text = re.sub(r"[^\w\s]", "", cleaned_text.lower())
        cleaned_text = re.sub(r"\d+", "", cleaned_text)
        lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
        cleaned_text = " ".join(lemmatized_words)
        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)

        # POS tagging
        words = word_tokenize(cleaned_text)
        tagged = pos_tag(words)

        polarities = []
        for word, tag in tagged:
            if word not in stopwords_en and (tag in adjective_tags or tag in verb_tags):
                word_pos_set.add((word, tag))
                sentiment = polarite_dict.get(word)

                if sentiment == "POS2":
                    polarities.append(1)
                if sentiment == "POS1":
                    polarities.append(0.5)
                elif sentiment == "NEG2":
                    polarities.append(-1)
                elif sentiment == "NEG1":
                    polarities.append(-0.5)
                elif sentiment == "NEU":
                    polarities.append(0)
                # OUT est ignoré

        if polarities:
            score = sum(polarities) / len(polarities)
            if score > 0.3:
                global_sentiment = "POS"
            elif score < -0.3:
                global_sentiment = "NEG"
            else:
                global_sentiment = "NEU"
        else:
            global_sentiment = "NEU"  # Aucun mot trouvé

        tweet_data.append((tweet_id, tweet_text, cleaned_text, global_sentiment, round(score, 3) if polarities else 0))


# DataFrame résultats
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])
df_word_pos = pd.DataFrame(list(word_pos_set), columns=["Mot", "Nature"])

#df_sentiments.to_csv("./Alexandre/tweets_classes.csv", index=False, sep=";", encoding="utf-8")
#df_word_pos.to_csv("adjectifs_et_verbes1.csv", index=False, sep=";", encoding="utf-8")


import matplotlib.pyplot as plt

# Créer le DataFrame avec les scores
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])

# Affichage de l'histogramme
plt.figure(figsize=(10, 6))
plt.hist(df_sentiments["Score"], bins=20, color="skyblue", edgecolor="black")
plt.title("Répartition des scores de sentiment des tweets")
plt.xlabel("Score moyen du tweet")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
#plt.savefig("histogramme_sentiments.png")
plt.show()


# Affichage de la répartition des sentiments (POS, NEU, NEG)
plt.figure(figsize=(6, 4))
sentiment_counts = df_sentiments["Sentiment"].value_counts().reindex(["POS", "NEU", "NEG"], fill_value=0)
sentiment_counts.plot(kind="bar", color=["green", "gray", "red"])
plt.title("Répartition des sentiments des tweets")
plt.xlabel("Sentiment")
plt.ylabel("Nombre de tweets")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
# plt.savefig("barplot_sentiments.png")
plt.show()
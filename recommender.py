import json
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class FoodRecommend:
    # Clean the data
    def clean_text(self,text):
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
        return text.strip()
    
    def __init__(self, data_path="food_data.json"):
        """
        Load food data
        """

        with open(data_path, "r", encoding="utf-8") as fd:
            self.data = json.load(fd)

        #Convert to Dataframe for easy handling
        self.df = pd.DataFrame(self.data)

        # We combine name + description + tags + flavour + cuisine
        # # This gives TF-IDF more context to match against
        self.df["combined_text"]=(
            self.df["name"] + " " +
            self.df["description"] + " " +
            self.df["tags"] + " " +
            self.df["flavour"] + " " +
            self.df["cuisine"]
        )
        # self.df["combined_text"] = self.df["combined_text"].fillna("")

        self.df["combined_text"] = self.df["combined_text"].apply(self.clean_text)
        
        # TF-IDF convert all food text into numeric vectors
        self.vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1,2)
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_text"])

        print(f"Loaded {len(self.df)} food items into knowledge base")

    def recommend(self,user_input, top_n=3):
        user_vector = self.vectorizer.transform([user_input])

        similarity = cosine_similarity(user_vector, self.tfidf_matrix)

        scores = similarity.flatten()

        top_indexes = scores.argsort()[::-1][:top_n]

        # result list
        results = []
        for index in top_indexes:
            food = self.df.iloc[index]
            results.append({
                "name":        food["name"],
                "description": food["description"],
                "flavour":     food["flavour"],
                "cuisine":     food["cuisine"],
                "category":    food["category"],
                "price":       food["price"],
                "calories":    food["calories"],
                "emoji":       food["emoji"],
                "score":       round(float(scores[index]), 3)
            })
        return results
    
    def get_all_categories(self):
        return sorted(self.df["category"].unique().tolist())
    
    def get_all_cuisines(self):
        return sorted(self.df["cuisine"].unique().tolist())
    
    def get_by_categories(self, category, top_n=5):
        """filters food item by categories directly"""
        filtered = self.df[self.df["category"]== category].head(top_n)
        return filtered.to_dict(orient= "records")

if __name__ == "__main__":
    print("=" * 40)
    print("  FoodByte Recommendation Engine Test")
    print("=" * 40)
    
    # Load the recommender
    r = FoodRecommend("food_data.json")
    
    print("\nType what you are craving!")
    print("Type 'quit' to exit\n")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        # Exit condition
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Bye! Enjoy your food.")
            break
        
        # Empty input
        if not user_input:
            print("Bot: Please type something!\n")
            continue
        
        # Too short input
        if len(user_input) < 3:
            print("Bot: Please be more specific!\n")
            continue
        
        # Get recommendations
        results = r.recommend(user_input, top_n=3)
        
        # No good matches
        if not results or results[0]["score"] == 0:
            print("Bot: Sorry I couldn't find anything for that.")
            print("     Try words like: spicy, sweet, sour, crispy, light, soup\n")
            continue
        
        # Show results
        print(f"\nBot: Here are my top picks for '{user_input}':")
        print("-" * 35)
        for i, item in enumerate(results, 1):
            print(f"{i}. {item['emoji']} {item['name']}")
            print(f"   Flavour  : {item['flavour']}")
            print(f"   Cuisine  : {item['cuisine']}")
            print(f"   Price    : Rs. {item['price']}")
            print(f"   Calories : {item['calories']} kcal")
            print(f"   Score    : {item['score']}")
            print()

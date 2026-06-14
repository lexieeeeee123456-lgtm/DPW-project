from review_db import ReviewDatabase

db = ReviewDatabase()
print(db.export_to_csv("reviews_export.csv"))
# print(len(db.get_all_reviews()))

# =========================================================
# db.py
# SQLite Database Manager for IMDb Reviews
# review_id format:
# tt0114709_1
# tt0114709_2
# =========================================================

import sqlite3
import pandas as pd


class ReviewDatabase:

    # init
    def __init__(self, db_path="imdb_reviews.db"):

        self.conn = sqlite3.connect(db_path)

        self.cursor = self.conn.cursor()

        self.create_table()

    # create table
    def create_table(self):

        self.cursor.execute("""

        CREATE TABLE IF NOT EXISTS reviews (

            review_id TEXT PRIMARY KEY,

            imdb_id TEXT,

            review TEXT
        )

        """)

        self.conn.commit()

    # generate review id
    def generate_review_id(self, imdb_id):

        self.cursor.execute(
            """

        SELECT COUNT(*)
        FROM reviews
        WHERE imdb_id = ?

        """,
            (imdb_id,),
        )

        count = self.cursor.fetchone()[0] + 1

        return f"{imdb_id}_{count}"

    # insert one review
    def insert_review(self, imdb_id, review):

        review_id = self.generate_review_id(imdb_id)

        self.cursor.execute(
            """

        INSERT INTO reviews (

            review_id,
            imdb_id,
            review

        )

        VALUES (?, ?, ?)

        """,
            (review_id, imdb_id, review),
        )

        self.conn.commit()

    # insert multiple review
    def insert_reviews(self, imdb_id, reviews):

        for review in reviews:

            review_id = self.generate_review_id(imdb_id)

            self.cursor.execute(
                """

            INSERT INTO reviews (

                review_id,
                imdb_id,
                review

            )

            VALUES (?, ?, ?)

            """,
                (review_id, imdb_id, review),
            )

        self.conn.commit()

    # get all reviews
    def get_all_reviews(self):

        query = """

        SELECT *
        FROM reviews

        """

        return pd.read_sql(query, self.conn)

    # get reviews by imdb id
    def get_reviews_by_movie(self, imdb_id):

        query = """

        SELECT *
        FROM reviews
        WHERE imdb_id = ?

        """

        return pd.read_sql(query, self.conn, params=(imdb_id,))

    # delete reviews by imdb id

    def delete_reviews_by_movie(self, imdb_id):

        self.cursor.execute(
            """

        DELETE FROM reviews
        WHERE imdb_id = ?

        """,
            (imdb_id,),
        )

        self.conn.commit()

    # export database to csv
    def export_to_csv(self, output_path="imdb_reviews.csv"):

        query = """

        SELECT *
        FROM reviews

        """

        df = pd.read_sql(query, self.conn)

        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        print(f"\nExported CSV -> {output_path}")

    # close database
    def close(self):

        self.conn.close()

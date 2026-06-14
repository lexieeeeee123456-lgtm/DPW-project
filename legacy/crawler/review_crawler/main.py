# IMDb Review Scraper
# Read IMDb IDs from CSV


from browser_driver import BrowserDriver
from review_db import ReviewDatabase

from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

import pandas as pd
import time
import random

# read imdb ids from csv
df_ids = pd.read_csv("imdb_id.csv")

movie_ids = df_ids["imdb_id"].tolist()

print("Total movies in CSV:", len(movie_ids))


# init database
db = ReviewDatabase()

# get existing imdb ids from db
existing_df = db.get_all_reviews()

existing_ids = set(existing_df["imdb_id"].unique())

print("Movies already in DB:", len(existing_ids))

# remove existing imdb ids
movie_ids = [imdb_id for imdb_id in movie_ids if imdb_id not in existing_ids]

print("Movies to scrape:", len(movie_ids))


# init browser
browser = BrowserDriver()

driver = browser.driver

driver.get("https://www.imdb.com/")
time.sleep(30)


# scrape loop
for imdb_id in movie_ids:

    print("\n===================================")
    print("Scraping:", imdb_id)

    url = f"https://www.imdb.com/title/{imdb_id}/reviews/"

    browser.get_page(url)

    # wait for imdb render

    print("Waiting for page...")

    time.sleep(random.uniform(1, 3))

    # click load more
    while True:

        try:

            load_more_button = WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CLASS_NAME, "ipl-load-more__button"))
            )

            driver.execute_script("arguments[0].scrollIntoView();", load_more_button)

            time.sleep(1)

            load_more_button.click()

            print("Clicked Load More")

            time.sleep(3)

        except:

            print("No more reviews")

            break

    # extract reviews
    review_elements = driver.find_elements(By.CLASS_NAME, "ipc-html-content-inner-div")

    reviews = []

    for element in review_elements:

        text = element.text.strip()

        if len(text) > 0:

            reviews.append(text)

    # remove duplicates
    reviews = list(dict.fromkeys(reviews))

    print("Reviews found:", len(reviews))

    # save to database
    db.insert_reviews(imdb_id, reviews)

    print("Saved to database")

# close
browser.close()

db.close()

print("\nDone.")

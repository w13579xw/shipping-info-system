"""Provide official news metadata to the demo's existing news views."""

import hashlib
import json
import logging
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

from bson import ObjectId
from django.utils.html import format_html


BASE_URL = 'https://www.gov.uk'
FEED_URL = (
    BASE_URL + '/api/search.json?filter_organisations=maritime-and-coastguard-agency'
    '&filter_content_store_document_type=news_story&order=-public_timestamp'
    '&count=35&fields=title,link,public_timestamp,description'
)
SNAPSHOT = Path(__file__).with_name('public_news_snapshot.json')
LOGGER = logging.getLogger(__name__)
next_refresh = 0


def fetch_articles():
    with urlopen(FEED_URL, timeout=3) as response:
        payload = json.loads(response.read(256 * 1024))

    articles = []
    for item in payload['results']:
        path = item.get('link', '')
        title = item.get('title', '').strip()
        if not title or not re.fullmatch(r'/government/news/[a-z0-9-]+', path):
            continue
        articles.append({
            'title': title,
            'date': date.fromisoformat(item['public_timestamp'][:10]).isoformat(),
            'summary': (item.get('description') or '').strip(),
            'url': BASE_URL + path,
        })
    return articles


def store_articles(collection, articles):
    for article in articles:
        article_id = ObjectId(hashlib.sha256(article['url'].encode()).hexdigest()[:24])
        words = re.findall(r'[a-z]{4,}', article['title'].lower())
        keywords = ' '.join(dict.fromkeys(words))
        summary = article['summary']
        body = format_html(
            '<p>{}</p><p>来源：英国海事与海岸警卫署（GOV.UK）'
            ' · <a href="{}" target="_blank" rel="noopener noreferrer">查看原文</a></p>',
            summary, article['url'],
        )
        collection.replace_one({'_id': article_id}, {
            **article, '_id': article_id, 'keywords': keywords,
            'body': str(body), 'content': summary,
        }, upsert=True)


@lru_cache(maxsize=1)
def snapshot_articles():
    return json.loads(SNAPSHOT.read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def snapshot_collection():
    from mongomock import MongoClient

    collection = MongoClient().demo.news
    store_articles(collection, snapshot_articles())
    return collection


def public_news_collection():
    global next_refresh
    collection = snapshot_collection()
    if monotonic() >= next_refresh:
        next_refresh = monotonic() + 1800
        try:
            store_articles(collection, fetch_articles())
            older = collection.find({}, {'_id': 1}).sort('date', -1).skip(100)
            collection.delete_many({'_id': {'$in': [article['_id'] for article in older]}})
        except (OSError, ValueError, KeyError, TypeError):
            LOGGER.warning('GOV.UK news refresh failed; using cached articles.')
    return collection

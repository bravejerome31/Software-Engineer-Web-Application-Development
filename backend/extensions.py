# backend/extensions.py
from flask_caching import Cache

# Set up a simple RAM-based cache. Default timeout is 5 minutes (300 seconds)
cache = Cache(config={
    'CACHE_TYPE': 'SimpleCache',
    'CACHE_DEFAULT_TIMEOUT': 300 
})
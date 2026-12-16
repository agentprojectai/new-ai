"""Generate the synthetic function-calling corpus for the agentic track.

Design goals:
  * BFCL-compatible: samples render through bfcl_eval's own
    formulate_system_prompt (classic plaintext / json docs / python ret_fmt)
    so training prompts byte-match evaluation prompts.
  * Categories mirror BFCL single-turn: simple, multiple, parallel,
    parallel_multiple, irrelevance — plus "big prompt" variants with many
    distractor functions to prepare for the live_* categories.
  * Function library is OURS (no BFCL test entries). A held-out function
    split gives an in-distribution generalization probe (valid.txt).
  * No test leakage: BFCL files are never read here.

DSL:
  F(name, description, params, *queries)      — a library function
  P(name, type, description, enum=None)       — a parameter (schema order)
  Q(text, **args)                             — query template:
      * keys of args are PARAMETER names
      * values are pool refs ("city"), enum-slot refs ("unit"),
        int-range refs ("int:1-7"), or literals ("lit:some text")
      * every {placeholder} in text must be a parameter name
      * params pinned by every query of a function become `required`

Usage:
  PYTHONPATH=. python -m scripts.agent_data --out data_agent --train 10000 --valid 900
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys

from bfcl_eval.constants.default_prompts import DEFAULT_SYSTEM_PROMPT_FORMAT
from bfcl_eval.model_handler.utils import (default_decode_ast_prompting,
                                           formulate_system_prompt)

# --------------------------------------------------------------------------
# Value pools for query slots
# --------------------------------------------------------------------------
POOLS: dict[str, list] = {
    "city": ["Paris", "Tokyo", "Berlin", "Madrid", "Sydney", "Toronto", "Seoul",
             "Lisbon", "Oslo", "Prague", "Vienna", "Dublin", "Zurich", "Milan",
             "Bangkok", "Osaka", "Cape Town", "Lima", "Chicago", "Denver"],
    "city2": ["London", "New York", "Singapore", "Mumbai", "Cairo", "Warsaw",
              "Budapest", "Helsinki", "Brussels", "Athens"],
    "person": ["Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace",
               "Hannah", "Ivan", "Julia", "Karim", "Lena", "Marco", "Nadia"],
    "product": ["wireless headphones", "mechanical keyboard", "espresso machine",
                "hiking boots", "yoga mat", "desk lamp", "backpack", "monitor stand",
                "water bottle", "noise-cancelling earbuds", "standing desk", "webcam"],
    "genre": ["jazz", "classical", "indie rock", "electronic", "hip-hop",
              "folk", "blues", "reggae", "ambient", "country"],
    "movie": ["The Last Horizon", "Midnight Harbor", "Paper Moons", "Steel Garden",
              "The Quiet Signal", "Desert Bloom", "Winter Circuit", "Cobalt Street"],
    "artist": ["Aurora Vale", "The Neon Owls", "Kito Maru", "Sable & Pine",
               "Lena Drift", "The Copper Foxes", "Juno Black", "River Assembly"],
    "food": ["sushi", "tacos", "pad thai", "margherita pizza", "ramen",
             "falafel", "paella", "banh mi", "gnocchi", "bibimbap"],
    "cuisine": ["italian", "japanese", "mexican", "indian", "thai", "french",
                "korean", "greek", "spanish", "vietnamese"],
    "sport": ["soccer", "basketball", "tennis", "cricket", "baseball",
              "volleyball", "hockey", "rugby", "cycling", "swimming"],
    "team": ["the Falcons", "the Rangers", "the Wolves", "the Mariners",
             "the Comets", "the Badgers", "the Lynx", "the Anchors"],
    "lang": ["French", "Spanish", "German", "Japanese", "Portuguese",
             "Turkish", "Swedish", "Vietnamese", "Polish", "Arabic"],
    "topic": ["quantum computing", "renewable energy", "marine biology",
              "urban planning", "classical mythology", "space exploration",
              "nutrition science", "film history"],
    "date": ["2026-03-14", "2026-05-02", "2026-06-21", "2026-09-08",
             "2026-11-30", "2026-12-24", "2027-01-15", "2027-02-28"],
    "time": ["09:00", "10:30", "12:00", "14:15", "16:45", "18:00", "21:30"],
    "album": ["Glass Orchard", "Low Tide", "Analog Heart", "Northern Lines",
              "Echo Park", "Velvet Static"],
    "email_topic": ["project update", "invoice reminder", "meeting notes",
                    "quarterly report", "onboarding steps", "design feedback",
                    "travel itinerary", "budget summary"],
    "file": ["report.pdf", "budget.xlsx", "notes.txt", "photo.jpg", "slides.pptx",
             "contract.docx", "dataset.csv", "logo.png"],
    "folder": ["Documents", "Downloads", "Pictures", "Projects", "Archive"],
    "device": ["living room lights", "thermostat", "front door lock", "coffee maker",
               "robot vacuum", "security camera", "kitchen speaker", "blinds"],
    "exercise": ["running", "cycling", "swimming", "weight training", "yoga"],
    "currency": ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "INR"],
    "stock": ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOG", "META"],
    "account": ["savings", "checking", "investment", "travel fund"],
    "playlist": ["Focus Flow", "Morning Run", "Dinner Jazz", "Road Trip",
                 "Deep Work", "Sunday Brunch"],
    "query": ["best noise-cancelling headphones under 200",
              "cheap flights to Lisbon in June", "how to brew pour-over coffee",
              "running shoes for flat feet", "wireless keyboards for programming"],
    "issue": ["slow login", "email sync failure", "payment declined",
              "password reset", "export error"],
    "airport": ["JFK", "LHR", "CDG", "NRT", "FRA", "SIN", "DXB", "SYD", "YYZ", "AMS"],
    "flight": ["BA117", "NH205", "LH441", "AF84", "UA92", "EK203", "QF12", "KL602"],
    "ref": ["AB7X2Q", "MK9P1L", "TR4W8E", "HZ3N6C", "QW2Y5R"],
    "hotel": ["HTL-4417", "HTL-9032", "HTL-1180", "HTL-7726"],
    "restaurant": ["The Copper Kettle", "Saffron Row", "Blue Anchor Bistro",
                   "Nonna's Kitchen", "Kaiten Sushi Bar", "The Grain House"],
    "event": ["team sync", "dentist appointment", "flight check-in", "dinner with Anna",
              "yoga class", "project demo", "book club", "parent-teacher meeting"],
    "channel": ["BBC One", "ESPN", "HBO", "National Geographic", "PBS"],
    "order": ["ORD-58213", "ORD-90471", "ORD-33096"],
    "coupon": ["SAVE20", "WELCOME10", "FREESHIP", "SPRING25"],
    "med": ["vitamin D", "ibuprofen", "allergy tablet", "iron supplement"],
    "news_title": ["market rally", "coastal storm", "championship final", "summit meeting"],
    "note_title": ["gift ideas", "weekend plans", "recipe to try", "workout log"],
    "newfile": ["final_report.docx", "draft_v2.txt", "cover_letter.pdf"],
    "door": ["front door", "garage door", "back door"],
    "attraction": ["the city museum", "botanical gardens", "the old lighthouse",
                   "art gallery", "zoological park"],
    "word": ["ephemeral", "ubiquitous", "pragmatic", "serendipity", "meticulous"],
    "task": ["call the dentist", "file the expense report", "water the plants",
             "reply to the client", "backup my laptop"],
    "timer_label": ["pomodoro", "tea", "stretch", "focus"],
    "meeting": ["sprint planning", "design review", "weekly standup", "budget sync"],
    "repo": ["ml-pipeline", "web-frontend", "data-tools", "ios-app"],
    "service": ["api-gateway", "billing-service", "search-indexer", "auth-service"],
    "server": ["web-01", "db-replica-2", "cache-node-5", "worker-9"],
    "game": ["Stellar Drift", "Pixel Kingdoms", "Ocean Depths", "Rally Legends"],
    "route": ["Highway 101", "I-95 north", "the ring road", "Market Street"],
    "place": ["the Eiffel Tower", "Central Station", "the old town", "the harbor"],
    "region": None,   # city + city2, filled below
    "num": ["5", "12", "7.5", "100", "3.14", "48"],
    "math": ["17 + 29", "6 * 7", "144 / 12", "25 - 9", "15% of 240"],
    "money": ["25.50", "120", "7.99", "340", "18.75"],
    "category_near": ["restaurant", "cafe", "pharmacy", "museum", "gas_station"],
    "unit_name": ["km", "miles", "kg", "pounds", "liters", "gallons"],
    "specialty": ["general", "dental", "dermatology", "pediatrics"],
    "hash_alg": ["md5", "sha1", "sha256"],
    "vac_mode": ["auto", "spot", "edge"],
}
POOLS["region"] = POOLS["city"] + POOLS["city2"]

# Irrelevance topics: queries that must NOT trigger any tool call
IRRELEVANCE_QUERIES = [
    "Why do leaves change color in autumn?",
    "Tell me a joke about programming.",
    "How do I solve a quadratic equation by hand?",
    "What's the meaning of life?",
    "Write a haiku about the ocean.",
    "Explain how photosynthesis works in simple terms.",
    "Should I learn piano or guitar first?",
    "What are some good names for a pet dragon?",
    "How long does it take to learn Japanese?",
    "Give me advice on writing a cover letter.",
    "What's the difference between a metaphor and a simile?",
    "How do astronomers measure the distance to stars?",
    "Suggest a plot for a mystery novel.",
    "Why is the sky blue?",
    "What exercises help with posture?",
    "How do I negotiate a salary offer?",
    "Explain recursion to a five year old.",
    "What makes a good cup of chai?",
    "How do tectonic plates cause earthquakes?",
    "Give me tips for public speaking.",
    "What's the best way to organize a bookshelf?",
    "How do black holes form?",
    "Tell me about the history of jazz music.",
    "What are some creative date night ideas?",
    "How does herd immunity work?",
    "What's the difference between RAM and storage?",
    "How do I read a pie chart effectively?",
    "What makes sourdough bread rise?",
    "Explain the rules of cricket to a beginner.",
    "How do monarch butterflies migrate?",
]


class F:
    def __init__(self, name, desc, params, *queries):
        self.name = name
        self.desc = desc
        self.params = params          # list[P] in schema order
        self.queries = list(queries)  # list[Q]

    def required_params(self) -> set:
        """Params pinned by EVERY query (schema `required`)."""
        pinned = None
        for q in self.queries:
            keys = set(q.args.keys())
            pinned = keys if pinned is None else (pinned & keys)
        return pinned or set()


class P:
    def __init__(self, name, type_, desc, enum=None):
        self.name = name
        self.type = type_
        self.desc = desc
        self.enum = enum


class Q:
    def __init__(self, qtext, /, **args):
        self.text = qtext
        self.args = args


def _lib() -> list[F]:
    L: list[F] = []

    def add(*fns):
        L.extend(fns)

    # ---- weather ----
    add(
        F("get_weather", "Get the current weather conditions for a city.",
          [P("city", "string", "City name"),
           P("unit", "string", "Temperature unit", ("celsius", "fahrenheit"))],
          Q("What's the weather in {city}?", city="city"),
          Q("Tell me the current conditions in {city}.", city="city"),
          Q("How is the weather in {city} right now?", city="city"),
          Q("Weather forecast for {city} in {unit}.", city="city", unit="unit")),
        F("get_forecast", "Get a multi-day forecast for a location.",
          [P("city", "string", "City name"), P("days", "integer", "Number of days (1-7)")],
          Q("Give me a {days}-day forecast for {city}.", city="city", days="int:1-7"),
          Q("What will the weather be like in {city} over the next {days} days?",
            city="city", days="int:1-7")),
        F("check_rain", "Check whether it will rain in a city today.",
          [P("city", "string", "City name")],
          Q("Will it rain in {city} today?", city="city"),
          Q("Do I need an umbrella in {city}?", city="city")),
        F("weather_alerts", "List active weather alerts for a region.",
          [P("region", "string", "State or region name")],
          Q("Are there any weather alerts for {region}?", region="region"),
          Q("Show active warnings in {region}.", region="region")),
        F("air_quality", "Get the air quality index for a city.",
          [P("city", "string", "City name")],
          Q("What's the air quality like in {city}?", city="city"),
          Q("Check the AQI for {city}.", city="city")),
    )
    # ---- maps / geo ----
    add(
        F("geocode", "Convert an address or place name into coordinates.",
          [P("query", "string", "Address or place to geocode")],
          Q("What are the coordinates of {query}?", query="place"),
          Q("Geocode this address: {query}.", query="place")),
        F("directions", "Get driving directions between two places.",
          [P("origin", "string", "Starting point"), P("destination", "string", "Ending point")],
          Q("How do I drive from {origin} to {destination}?", origin="city", destination="city2"),
          Q("Directions from {origin} to {destination} please.", origin="city2", destination="city")),
        F("nearby_places", "Find places of a category near a location.",
          [P("location", "string", "Center location"),
           P("category", "string", "Place category",
             ("restaurant", "cafe", "pharmacy", "museum", "gas_station"))],
          Q("Find a {category} near {location}.", category="category_near", location="city"),
          Q("Where is the closest {category} to {location}?",
            category="category_near", location="city2")),
        F("distance", "Compute the distance between two cities.",
          [P("from_city", "string", "Origin city"), P("to_city", "string", "Destination city")],
          Q("How far is it from {from_city} to {to_city}?", from_city="city", to_city="city2"),
          Q("Distance between {from_city} and {to_city} in kilometers.",
            from_city="city2", to_city="city")),
        F("traffic", "Get current traffic conditions on a route.",
          [P("route", "string", "Route or highway name")],
          Q("How is traffic on {route}?", route="route"),
          Q("Any delays on {route} right now?", route="route")),
    )
    # ---- flights ----
    add(
        F("search_flights", "Search for flights between two airports.",
          [P("origin", "string", "Departure airport code"),
           P("destination", "string", "Arrival airport code"),
           P("date", "string", "Departure date in YYYY-MM-DD")],
          Q("Find flights from {origin} to {destination} on {date}.",
            origin="airport", destination="airport", date="date"),
          Q("I need a flight {origin} to {destination} departing {date}.",
            origin="airport", destination="airport", date="date")),
        F("flight_status", "Check the status of a flight by number.",
          [P("flight_number", "string", "Flight number")],
          Q("What's the status of flight {flight_number}?", flight_number="flight"),
          Q("Is flight {flight_number} on time?", flight_number="flight")),
        F("book_flight", "Book a flight seat for a passenger.",
          [P("flight_number", "string", "Flight number"),
           P("passenger", "string", "Passenger name"),
           P("seat_class", "string", "Cabin class", ("economy", "premium", "business"))],
          Q("Book {seat_class} seat on flight {flight_number} for {passenger}.",
            flight_number="flight", passenger="person", seat_class="class"),
          Q("Reserve a {seat_class} ticket on {flight_number} for passenger {passenger}.",
            flight_number="flight", passenger="person", seat_class="class")),
        F("check_in", "Check in for a flight with a booking reference.",
          [P("booking_ref", "string", "Booking reference code"),
           P("passenger", "string", "Passenger name")],
          Q("Check in {passenger} with booking {booking_ref}.",
            passenger="person", booking_ref="ref"),
          Q("I'd like to check in for booking {booking_ref}, passenger {passenger}.",
            passenger="person", booking_ref="ref")),
        F("baggage_allowance", "Look up baggage allowance for a flight.",
          [P("flight_number", "string", "Flight number")],
          Q("What's the baggage allowance on {flight_number}?", flight_number="flight"),
          Q("How many bags can I take on flight {flight_number}?", flight_number="flight")),
    )
    # ---- hotels ----
    add(
        F("search_hotels", "Search for hotels in a city.",
          [P("city", "string", "City name"), P("checkin", "string", "Check-in date YYYY-MM-DD"),
           P("nights", "integer", "Number of nights")],
          Q("Find hotels in {city} from {checkin} for {nights} nights.",
            city="city", checkin="date", nights="int:1-10"),
          Q("I need a room in {city} starting {checkin}, {nights} nights.",
            city="city", checkin="date", nights="int:1-10")),
        F("hotel_details", "Get details and amenities for a hotel.",
          [P("hotel_id", "string", "Hotel identifier")],
          Q("Tell me about hotel {hotel_id}.", hotel_id="hotel"),
          Q("What amenities does hotel {hotel_id} have?", hotel_id="hotel")),
        F("book_hotel", "Reserve a hotel room.",
          [P("hotel_id", "string", "Hotel identifier"), P("guest", "string", "Guest name"),
           P("rooms", "integer", "Number of rooms")],
          Q("Book {rooms} room at hotel {hotel_id} for {guest}.",
            hotel_id="hotel", guest="person", rooms="int:1-3"),
          Q("Reserve hotel {hotel_id} for {guest}, {rooms} room(s).",
            hotel_id="hotel", guest="person", rooms="int:1-3")),
        F("cancel_booking", "Cancel an existing reservation by reference.",
          [P("reference", "string", "Reservation reference")],
          Q("Cancel my reservation {reference}.", reference="ref"),
          Q("Please cancel booking reference {reference}.", reference="ref")),
    )
    # ---- restaurants / food ----
    add(
        F("search_restaurants", "Search restaurants by cuisine and city.",
          [P("cuisine", "string", "Cuisine type"), P("city", "string", "City name"),
           P("sort", "string", "Sort order", ("relevance", "rating", "distance"))],
          Q("Find {cuisine} restaurants in {city}.", cuisine="cuisine", city="city"),
          Q("Show me top {cuisine} places to eat in {city} sorted by {sort}.",
            cuisine="cuisine", city="city", sort="sort")),
        F("reserve_table", "Reserve a table at a restaurant.",
          [P("restaurant", "string", "Restaurant name"),
           P("party_size", "integer", "Number of guests"),
           P("time", "string", "Reservation time HH:MM")],
          Q("Book a table for {party_size} at {restaurant} at {time}.",
            restaurant="restaurant", party_size="int:2-8", time="time"),
          Q("I'd like a table for {party_size} people at {restaurant}, {time} please.",
            restaurant="restaurant", party_size="int:2-8", time="time")),
        F("menu_lookup", "Look up the menu of a restaurant.",
          [P("restaurant", "string", "Restaurant name")],
          Q("What's on the menu at {restaurant}?", restaurant="restaurant"),
          Q("Show me the menu for {restaurant}.", restaurant="restaurant")),
        F("food_delivery", "Order food for delivery from a restaurant.",
          [P("restaurant", "string", "Restaurant name"), P("address", "string", "Delivery address")],
          Q("Deliver food from {restaurant} to {address}.",
            restaurant="restaurant", address="city2"),
          Q("Order from {restaurant} and send it to {address}.",
            restaurant="restaurant", address="city")),
        F("calories", "Estimate calories for a dish.",
          [P("dish", "string", "Dish name")],
          Q("How many calories are in {dish}?", dish="food"),
          Q("What's the calorie count of a serving of {dish}?", dish="food")),
    )
    # ---- calendar ----
    add(
        F("create_event", "Create a calendar event.",
          [P("title", "string", "Event title"), P("date", "string", "Event date YYYY-MM-DD"),
           P("time", "string", "Start time HH:MM")],
          Q("Create an event '{title}' on {date} at {time}.",
            title="event", date="date", time="time"),
          Q("Schedule '{title}' for {date} {time}.", title="event", date="date", time="time")),
        F("list_events", "List events on a given day.",
          [P("date", "string", "Date YYYY-MM-DD")],
          Q("What's on my calendar for {date}?", date="date"),
          Q("List my events on {date}.", date="date")),
        F("delete_event", "Delete a calendar event by title.",
          [P("title", "string", "Event title")],
          Q("Delete the event '{title}'.", title="event"),
          Q("Remove '{title}' from my calendar.", title="event")),
        F("free_slots", "Find free time slots on a day.",
          [P("date", "string", "Date YYYY-MM-DD"),
           P("duration_minutes", "integer", "Slot length in minutes")],
          Q("When am I free on {date}?", date="date"),
          Q("Find {duration_minutes}-minute openings in my schedule on {date}.",
            date="date", duration_minutes="int:15-120")),
        F("move_event", "Reschedule an event to a new date.",
          [P("title", "string", "Event title"), P("new_date", "string", "New date YYYY-MM-DD")],
          Q("Move '{title}' to {new_date}.", title="event", new_date="date"),
          Q("Reschedule {title} for {new_date}.", title="event", new_date="date")),
    )
    # ---- email ----
    add(
        F("send_email", "Send an email to a recipient.",
          [P("to", "string", "Recipient address"), P("subject", "string", "Email subject")],
          Q("Email {to} about the {subject}.", to="person", subject="email_topic"),
          Q("Send a message to {to} with subject '{subject}'.",
            to="person", subject="email_topic")),
        F("read_inbox", "Read the latest emails in the inbox.",
          [P("limit", "integer", "Maximum number of emails to return")],
          Q("Show my latest {limit} emails.", limit="int:1-20"),
          Q("Read the {limit} newest messages in my inbox.", limit="int:1-10")),
        F("search_email", "Search emails by keyword.",
          [P("keyword", "string", "Search keyword")],
          Q("Find emails containing '{keyword}'.", keyword="email_topic"),
          Q("Search my mail for {keyword}.", keyword="email_topic")),
        F("archive_email", "Archive an email by subject.",
          [P("subject", "string", "Subject line to archive")],
          Q("Archive the email about {subject}.", subject="email_topic"),
          Q("Move the '{subject}' message to the archive.", subject="email_topic")),
    )
    # ---- messaging / social ----
    add(
        F("send_sms", "Send a text message to a phone number.",
          [P("to", "string", "Recipient name or number"), P("message", "string", "Message body")],
          Q("Text {to} that I'll be late.", to="person", message="lit:I'll be late."),
          Q("Send an SMS to {to} saying the meeting moved.", to="person",
            message="lit:The meeting moved.")),
        F("post_status", "Post a status update to social media.",
          [P("text", "string", "Status text"),
           P("visibility", "string", "Audience", ("public", "friends", "private"))],
          Q("Post the status update '{text}'.", text="status"),
          Q("Share '{text}' with {visibility} visibility.", text="status", visibility="visibility")),
        F("find_contacts", "Look up contact details by name.",
          [P("name", "string", "Contact name")],
          Q("Find the phone number for {name}.", name="person"),
          Q("Look up contact {name}.", name="person")),
        F("schedule_message", "Schedule a message for later delivery.",
          [P("to", "string", "Recipient"), P("send_at", "string", "Send time HH:MM")],
          Q("Send a message to {to} at {send_at}.", to="person", send_at="time"),
          Q("Remind {to} at {send_at} via text.", to="person", send_at="time")),
    )
    # ---- music ----
    add(
        F("play_music", "Play a song or playlist on a music service.",
          [P("track", "string", "Song or playlist name")],
          Q("Play {track}.", track="playlist"),
          Q("Put on {track} please.", track="album")),
        F("search_songs", "Search for songs by artist or genre.",
          [P("query", "string", "Search text"), P("limit", "integer", "Max results")],
          Q("Find songs by {query}.", query="artist", limit="int:1-10"),
          Q("Search for {query} tracks, top {limit}.", query="genre", limit="int:1-10")),
        F("add_to_playlist", "Add a track to a playlist.",
          [P("track", "string", "Track name"), P("playlist", "string", "Playlist name")],
          Q("Add {track} to the {playlist} playlist.", track="album", playlist="playlist"),
          Q("Put {track} into {playlist}.", track="album", playlist="playlist")),
        F("now_playing", "Show what is currently playing.",
          [],
          Q("What's playing right now?"),
          Q("What song is on?")),
        F("set_volume", "Set the playback volume.",
          [P("level", "integer", "Volume percent 0-100")],
          Q("Set volume to {level} percent.", level="int:0-100"),
          Q("Turn the music down to {level}%.", level="int:10-80")),
    )
    # ---- movies / tv ----
    add(
        F("search_movies", "Search for movies by title or genre.",
          [P("genre", "string", "Genre filter", ("action", "comedy", "drama", "sci-fi", "documentary"))],
          Q("Find {genre} movies.", genre="genre"),
          Q("Show me something {genre} to watch.", genre="genre")),
        F("movie_showtimes", "Get cinema showtimes for a movie.",
          [P("movie", "string", "Movie title"), P("city", "string", "City name")],
          Q("When can I see {movie} in {city}?", movie="movie", city="city"),
          Q("Showtimes for {movie} near {city}.", movie="movie", city="city2")),
        F("watchlist_add", "Add a movie to the watchlist.",
          [P("movie", "string", "Movie title")],
          Q("Add {movie} to my watchlist.", movie="movie"),
          Q("I want to watch {movie} later.", movie="movie")),
        F("tv_schedule", "Get tonight's TV schedule for a channel.",
          [P("channel", "string", "Channel name")],
          Q("What's on {channel} tonight?", channel="channel"),
          Q("Tonight's lineup for {channel}.", channel="channel")),
    )
    # ---- shopping ----
    add(
        F("product_search", "Search for products by keyword.",
          [P("keyword", "string", "Search keyword"),
           P("sort", "string", "Sort order", ("relevance", "price", "rating"))],
          Q("Search for {keyword}.", keyword="query"),
          Q("Find {keyword}, sorted by {sort}.", keyword="query", sort="sort")),
        F("add_to_cart", "Add a product to the shopping cart.",
          [P("product", "string", "Product name"), P("quantity", "integer", "Quantity")],
          Q("Add {product} to my cart.", product="product"),
          Q("Put {quantity} of {product} in the basket.",
            product="product", quantity="int:1-5")),
        F("price_check", "Check the current price of a product.",
          [P("product", "string", "Product name")],
          Q("How much does {product} cost?", product="product"),
          Q("What's the price of {product}?", product="product")),
        F("track_order", "Track a package by order number.",
          [P("order_id", "string", "Order identifier")],
          Q("Where is my order {order_id}?", order_id="order"),
          Q("Track package {order_id}.", order_id="order")),
        F("apply_coupon", "Apply a discount coupon to the cart.",
          [P("code", "string", "Coupon code")],
          Q("Apply coupon {code}.", code="coupon"),
          Q("Use discount code {code} at checkout.", code="coupon")),
    )
    # ---- finance ----
    add(
        F("get_balance", "Get the balance of an account.",
          [P("account", "string", "Account type", ("savings", "checking", "investment"))],
          Q("What's my {account} balance?", account="account"),
          Q("Check how much is in the {account} account.", account="account")),
        F("transfer_money", "Transfer money between accounts.",
          [P("from_account", "string", "Source account"), P("to_account", "string", "Destination account"),
           P("amount", "float", "Amount to transfer")],
          Q("Move {amount} from {from_account} to {to_account}.",
            from_account="account", to_account="account", amount="money"),
          Q("Transfer {amount} dollars from my {from_account} account to {to_account}.",
            from_account="account", to_account="account", amount="money")),
        F("stock_quote", "Get the current stock price for a ticker.",
          [P("ticker", "string", "Stock ticker symbol")],
          Q("What's the price of {ticker}?", ticker="stock"),
          Q("Quote {ticker} for me.", ticker="stock")),
        F("currency_convert", "Convert an amount between currencies.",
          [P("amount", "float", "Amount"), P("from_currency", "string", "Source currency"),
           P("to_currency", "string", "Target currency")],
          Q("Convert {amount} {from_currency} to {to_currency}.",
            from_currency="currency", to_currency="currency", amount="money"),
          Q("How many {to_currency} is {amount} {from_currency}?",
            from_currency="currency", to_currency="currency", amount="money")),
        F("spending_summary", "Summarize spending for a period.",
          [P("category", "string", "Expense category",
             ("food", "travel", "entertainment", "utilities", "groceries"))],
          Q("How much did I spend on {category} this month?", category="spend_cat"),
          Q("Summarize my {category} expenses.", category="spend_cat")),
    )
    # ---- health / fitness ----
    add(
        F("log_workout", "Log an exercise session.",
          [P("exercise", "string", "Exercise type"), P("minutes", "integer", "Duration in minutes")],
          Q("Log {minutes} minutes of {exercise}.", exercise="exercise", minutes="int:10-90"),
          Q("I did {exercise} for {minutes} minutes.", exercise="exercise", minutes="int:15-60")),
        F("steps_today", "Get today's step count.",
          [],
          Q("How many steps have I taken today?"),
          Q("Check my step count.")),
        F("water_intake", "Log a glass of water intake.",
          [P("glasses", "integer", "Number of glasses")],
          Q("I drank {glasses} glasses of water.", glasses="int:1-8"),
          Q("Log {glasses} glasses of water for me.", glasses="int:1-6")),
        F("find_clinic", "Find a clinic near a location.",
          [P("city", "string", "City name"),
           P("specialty", "string", "Medical specialty",
             ("general", "dental", "dermatology", "pediatrics"))],
          Q("Find a {specialty} clinic in {city}.", specialty="specialty", city="city"),
          Q("Where can I see a {specialty} doctor in {city}?",
            specialty="specialty", city="city2")),
        F("medication_reminder", "Set a reminder to take medication.",
          [P("medication", "string", "Medication name"), P("time", "string", "Time HH:MM")],
          Q("Remind me to take {medication} at {time}.", medication="med", time="time"),
          Q("Set a pill reminder for {medication}, {time}.", medication="med", time="time")),
    )
    # ---- news ----
    add(
        F("news_headlines", "Get top news headlines for a topic.",
          [P("topic", "string", "News topic")],
          Q("What are the latest headlines about {topic}?", topic="topic"),
          Q("Show me top stories on {topic}.", topic="topic")),
        F("news_sources", "List news sources matching a query.",
          [P("query", "string", "Source search query")],
          Q("Find news outlets about {query}.", query="topic"),
          Q("Which sources cover {query}?", query="topic")),
        F("breaking_news", "Check for breaking news alerts.",
          [],
          Q("Is there any breaking news right now?"),
          Q("Any urgent alerts today?")),
        F("article_lookup", "Look up an article by headline.",
          [P("headline", "string", "Article headline")],
          Q("Find the article titled '{headline}'.", headline="news_title"),
          Q("Open the story about {headline}.", headline="news_title")),
    )
    # ---- sports ----
    add(
        F("sports_score", "Get the latest score for a sport.",
          [P("sport", "string", "Sport name")],
          Q("What's the latest {sport} score?", sport="sport"),
          Q("Any {sport} games on right now?", sport="sport")),
        F("team_fixtures", "Get upcoming fixtures for a team.",
          [P("team", "string", "Team name")],
          Q("When do {team} play next?", team="team"),
          Q("Show the fixture list for {team}.", team="team")),
        F("player_stats", "Get season statistics for a player.",
          [P("player", "string", "Player name"), P("sport", "string", "Sport")],
          Q("How is {player} performing in {sport} this season?",
            player="person", sport="sport"),
          Q("Stats for {player} in {sport}.", player="person", sport="sport")),
        F("standings", "Get league standings for a sport.",
          [P("sport", "string", "Sport name")],
          Q("Show me the {sport} standings.", sport="sport"),
          Q("What's the {sport} league table?", sport="sport")),
    )
    # ---- files / notes ----
    add(
        F("find_file", "Search for a file by name.",
          [P("name", "string", "File name pattern"), P("folder", "string", "Folder to search")],
          Q("Find {name} in my {folder} folder.", name="file", folder="folder"),
          Q("Locate the file {name}.", name="file")),
        F("create_note", "Create a new note with a title.",
          [P("title", "string", "Note title"), P("content", "string", "Note body")],
          Q("Make a note titled '{title}'.", title="note_title"),
          Q("Create a note: {title}.", title="note_title")),
        F("delete_file", "Delete a file by name.",
          [P("name", "string", "File name")],
          Q("Delete the file {name}.", name="file"),
          Q("Remove {name} permanently.", name="file")),
        F("share_file", "Share a file with another user.",
          [P("name", "string", "File name"), P("with_user", "string", "Recipient")],
          Q("Share {name} with {with_user}.", name="file", with_user="person"),
          Q("Give {with_user} access to {name}.", name="file", with_user="person")),
        F("rename_file", "Rename a file.",
          [P("name", "string", "Current file name"), P("new_name", "string", "New file name")],
          Q("Rename {name} to {new_name}.", name="file", new_name="newfile"),
          Q("Call {name} {new_name} from now on.", name="file", new_name="newfile")),
    )
    # ---- devices / smart home ----
    add(
        F("set_device", "Control a smart home device.",
          [P("device", "string", "Device name"),
           P("action", "string", "Action to perform",
             ("turn_on", "turn_off", "toggle", "set_temperature", "lock"))],
          Q("Turn the {device} on.", device="device", action="lit:turn_on"),
          Q("Turn the {device} off.", device="device", action="lit:turn_off"),
          Q("Set the {device} to 21 degrees.", device="device", action="lit:set_temperature")),
        F("device_status", "Get the status of a smart device.",
          [P("device", "string", "Device name")],
          Q("What's the status of the {device}?", device="device"),
          Q("Is the {device} on?", device="device")),
        F("start_vacuum", "Start the robot vacuum cleaning.",
          [P("mode", "string", "Cleaning mode", ("auto", "spot", "edge"))],
          Q("Start the vacuum in {mode} mode.", mode="vac_mode"),
          Q("Have the robot clean the house ({mode}).", mode="vac_mode")),
        F("lock_door", "Lock or unlock a door.",
          [P("door", "string", "Door name"),
           P("state", "string", "Desired state", ("locked", "unlocked"))],
          Q("Make sure the {door} is locked.", door="door", state="lit:locked"),
          Q("Unlock the {door}.", door="door", state="lit:unlocked")),
    )
    # ---- travel / experiences ----
    add(
        F("attraction_info", "Get information about a tourist attraction.",
          [P("attraction", "string", "Attraction name")],
          Q("Tell me about {attraction}.", attraction="attraction"),
          Q("What are the opening hours of {attraction}?", attraction="attraction")),
        F("book_tickets", "Book tickets for an event or attraction.",
          [P("attraction", "string", "Event or venue"), P("quantity", "integer", "Number of tickets"),
           P("date", "string", "Visit date YYYY-MM-DD")],
          Q("Get {quantity} tickets for {attraction} on {date}.",
            attraction="attraction", quantity="int:1-6", date="date"),
          Q("Book {quantity} entries to {attraction} for {date}.",
            attraction="attraction", quantity="int:1-4", date="date")),
        F("tour_search", "Search for guided tours in a city.",
          [P("city", "string", "City name"), P("language", "string", "Tour language")],
          Q("Find tours in {city} offered in {language}.", city="city", language="lang"),
          Q("Any guided tours of {city} in {language}?", city="city2", language="lang")),
        F("visa_requirements", "Look up visa requirements for a nationality.",
          [P("nationality", "string", "Passport nationality"),
           P("destination", "string", "Destination country")],
          Q("Do I need a visa for {destination} if I'm {nationality}?",
            destination="city", nationality="lang"),
          Q("Visa rules for {nationality} citizens visiting {destination}.",
            destination="city2", nationality="lang")),
    )
    # ---- education ----
    add(
        F("define_word", "Look up the definition of a word.",
          [P("word", "string", "Word to define")],
          Q("What does {word} mean?", word="word"),
          Q("Define {word} for me.", word="word")),
        F("translate_text", "Translate text between languages.",
          [P("text", "string", "Text to translate"),
           P("target_language", "string", "Target language")],
          Q("Translate '{text}' into {target_language}.", text="query", target_language="lang"),
          Q("How do you say {text} in {target_language}?", text="query", target_language="lang")),
        F("course_search", "Search for online courses by subject.",
          [P("subject", "string", "Course subject"),
           P("level", "string", "Difficulty level", ("beginner", "intermediate", "advanced"))],
          Q("Find {level} courses on {subject}.", subject="topic", level="level"),
          Q("I want to learn {subject} at {level} level.", subject="topic", level="level")),
        F("flashcards", "Create a flashcard deck from terms.",
          [P("topic", "string", "Deck topic"), P("count", "integer", "Number of cards")],
          Q("Make {count} flashcards about {topic}.", topic="topic", count="int:5-20"),
          Q("Create a {topic} deck with {count} cards.", topic="topic", count="int:5-15")),
    )
    # ---- productivity ----
    add(
        F("create_task", "Create a to-do task.",
          [P("title", "string", "Task title"),
           P("priority", "string", "Priority", ("high", "normal", "low"))],
          Q("Add a task: {title}.", title="task"),
          Q("I need to {title} with {priority} priority.", title="task", priority="priority")),
        F("list_tasks", "List open tasks.",
          [P("filter", "string", "Filter", ("all", "today", "overdue"))],
          Q("Show all my tasks.", filter="lit:all"),
          Q("Show today's tasks.", filter="lit:today"),
          Q("Show overdue tasks.", filter="lit:overdue")),
        F("complete_task", "Mark a task as done.",
          [P("title", "string", "Task title")],
          Q("Mark '{title}' as completed.", title="task"),
          Q("I finished {title}, check it off.", title="task")),
        F("start_timer", "Start a focus timer.",
          [P("minutes", "integer", "Timer length in minutes"), P("label", "string", "Timer label")],
          Q("Start a {minutes}-minute timer for {label}.", minutes="int:5-60", label="timer_label"),
          Q("Set timer {label} for {minutes} minutes.", label="timer_label", minutes="int:10-45")),
        F("meeting_notes", "Retrieve notes from a meeting.",
          [P("meeting", "string", "Meeting name")],
          Q("Pull up the notes from {meeting}.", meeting="meeting"),
          Q("Show what was discussed at {meeting}.", meeting="meeting")),
    )
    # ---- utilities ----
    add(
        F("get_time", "Get the current time in a timezone.",
          [P("timezone", "string", "IANA timezone or city")],
          Q("What time is it in {timezone}?", timezone="city"),
          Q("Current time for {timezone}.", timezone="city2")),
        F("convert_units", "Convert a measurement between units.",
          [P("value", "float", "Value to convert"), P("from_unit", "string", "Source unit"),
           P("to_unit", "string", "Target unit")],
          Q("Convert {value} {from_unit} to {to_unit}.",
            value="num", from_unit="unit_name", to_unit="unit_name"),
          Q("How many {to_unit} is {value} {from_unit}?",
            value="num", from_unit="unit_name", to_unit="unit_name")),
        F("random_number", "Generate a random integer in a range.",
          [P("min", "integer", "Lower bound"), P("max", "integer", "Upper bound")],
          Q("Give me a random number between {min} and {max}.", min="int:1-50", max="int:51-100"),
          Q("Pick a number from {min} to {max}.", min="int:1-10", max="int:11-99")),
        F("calculate", "Evaluate an arithmetic expression.",
          [P("expression", "string", "Math expression")],
          Q("What is {expression}?", expression="math"),
          Q("Calculate {expression} for me.", expression="math")),
        F("timer_set", "Set a countdown timer.",
          [P("seconds", "integer", "Countdown seconds")],
          Q("Set a timer for {seconds} seconds.", seconds="int:30-600"),
          Q("Count down {seconds} seconds.", seconds="int:15-300")),
        F("hash_text", "Compute a checksum of text.",
          [P("text", "string", "Input text"),
           P("algorithm", "string", "Hash algorithm", ("md5", "sha1", "sha256"))],
          Q("Hash '{text}' with {algorithm}.", text="query", algorithm="hash_alg"),
          Q("Compute the {algorithm} of {text}.", text="query", algorithm="hash_alg")),
    )
    # ---- cloud / dev ----
    add(
        F("create_repo", "Create a new code repository.",
          [P("name", "string", "Repository name"), P("private", "boolean", "Whether repo is private")],
          Q("Create a repo called {name}.", name="repo"),
          Q("Start a new private {name} repository for me.", name="repo", private="lit:True")),
        F("list_issues", "List open issues in a repository.",
          [P("repo", "string", "Repository name"),
           P("state", "string", "Issue state", ("open", "closed", "all"))],
          Q("Show open issues in {repo}.", repo="repo", state="lit:open"),
          Q("What {state} issues does {repo} have?", repo="repo", state="issue_state")),
        F("deploy_status", "Check the deployment status of a service.",
          [P("service", "string", "Service name")],
          Q("Is {service} deployed successfully?", service="service"),
          Q("Deployment status of {service}.", service="service")),
        F("server_metrics", "Get CPU and memory metrics for a server.",
          [P("server", "string", "Server hostname")],
          Q("How is the {server} holding up?", server="server"),
          Q("Show metrics for server {server}.", server="server")),
    )
    # ---- games / entertainment ----
    add(
        F("game_news", "Get news about a video game.",
          [P("game", "string", "Game title")],
          Q("Any updates on {game}?", game="game"),
          Q("What's new in {game}?", game="game")),
        F("dice_roll", "Roll dice with a given number of sides.",
          [P("sides", "integer", "Number of dice sides"), P("count", "integer", "Number of dice")],
          Q("Roll {count} d{sides} dice.", count="int:1-5", sides="int:4-20"),
          Q("Throw {count} dice with {sides} sides.", count="int:1-3", sides="int:6-12")),
        F("trivia", "Get a trivia question on a topic.",
          [P("topic", "string", "Trivia topic")],
          Q("Give me a trivia question about {topic}.", topic="topic"),
          Q("Test me on {topic}.", topic="topic")),
    )
    return L


# --------------------------------------------------------------------------
# Filling
# --------------------------------------------------------------------------
def _cast(v, p: P):
    if p.type == "integer" and not isinstance(v, int):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return int(v)
    if p.type == "float" and not isinstance(v, float):
        return float(v)
    if p.type == "boolean" and not isinstance(v, bool):
        return str(v).lower() in ("true", "1", "yes")
    if p.type == "array" and not isinstance(v, list):
        return [v]
    return v


def _fill_ref(rng: random.Random, ref: str, p: P | None):
    if ref.startswith("lit:"):
        raw = ref[4:]
        if raw in ("True", "False"):
            return raw == "True"
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            pass
        return raw
    if ref.startswith("int:"):
        lo, hi = ref[4:].split("-")
        return rng.randint(int(lo), int(hi))
    if ref in POOLS and POOLS[ref] is not None:
        return rng.choice(POOLS[ref])
    if p is not None:
        if p.enum:
            return rng.choice(list(p.enum))
        if p.type == "integer":
            return rng.randint(1, 50)
        if p.type == "float":
            return round(rng.uniform(1, 100), 2)
        if p.type == "boolean":
            return rng.choice([True, False])
        return rng.choice(POOLS["city"])
    return ref


def fill_query(rng: random.Random, fn: F, q: Q):
    """-> (user_text, args_in_schema_order) with text/args slot consistency."""
    for m in re.findall(r"\{(\w+)\}", q.text):
        if m not in q.args:
            raise AssertionError(f"{fn.name}: text slot {m!r} not in args {list(q.args)}")
    by_name = {p.name: p for p in fn.params}
    for k in q.args:
        if k not in by_name:
            raise AssertionError(f"{fn.name}: arg {k!r} is not a parameter")

    # resolve refs; params sharing a pool ref get DISTINCT values
    slots: dict[str, object] = {}
    by_ref: dict[str, list[str]] = {}
    for k, ref in q.args.items():
        by_ref.setdefault(ref, []).append(k)
    for ref, keys in by_ref.items():
        if ref.startswith("lit:") or ref.startswith("int:"):
            for k in keys:
                slots[k] = _fill_ref(rng, ref, by_name[k])
        elif ref in POOLS and POOLS[ref] is not None and len(keys) > 1:
            pool = POOLS[ref]
            if len(pool) >= len(keys):
                picks = rng.sample(pool, len(keys))
            else:
                picks = [rng.choice(pool) for _ in keys]
            for k, v in zip(keys, picks):
                slots[k] = v
        else:
            for k in keys:
                slots[k] = _fill_ref(rng, ref, by_name[k])

    # enum params must carry a legal enum value (pools may collide by name)
    for p in fn.params:
        if p.enum and p.name in slots and slots[p.name] not in p.enum:
            slots[p.name] = rng.choice(list(p.enum))

    text = q.text.format(**slots)
    args = {p.name: _cast(slots[p.name], p) for p in fn.params if p.name in slots}
    return text, args


def _py_literal(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(repr(str(x)) for x in v) + "]"
    return repr(str(v))


def render_answer(calls: list[tuple[str, dict]]) -> str:
    """Canonical python-format BFCL answer: [fn(a=1, b='x'), ...]."""
    parts = []
    for name, args in calls:
        inner = ", ".join(f"{k}={_py_literal(v)}" for k, v in args.items())
        parts.append(f"{name}({inner})")
    return "[" + ", ".join(parts) + "]"


def fn_schema(fn: F) -> dict:
    props = {}
    for p in fn.params:
        prop = {"type": p.type, "description": p.desc}
        if p.enum:
            prop["enum"] = list(p.enum)
        props[p.name] = prop
    return {
        "name": fn.name,
        "description": fn.desc,
        "parameters": {"type": "object", "properties": props,
                       "required": sorted(fn.required_params())},
    }


def render_prompt(functions: list[F], user_text: str) -> str:
    schemas = [fn_schema(f) for f in functions]
    sys_p = formulate_system_prompt(DEFAULT_SYSTEM_PROMPT_FORMAT, schemas)
    return sys_p + "\n\n" + user_text + "\n"


def build_sample(rng: random.Random, lib: list[F], heldout: list[F], category: str):
    """-> (full_text, meta). full_text = prompt + answer + '\\n'."""
    calls: list[tuple[str, dict]] | None
    target: str | None = None

    if category == "irrelevance":
        fns = rng.sample(lib, rng.randint(1, 4))
        user = rng.choice(IRRELEVANCE_QUERIES)
        target = "No function call needed."
        calls = None
    elif category == "simple":
        fn = rng.choice(lib)
        text, args = fill_query(rng, fn, rng.choice(fn.queries))
        user, calls = text, [(fn.name, args)]
        fns = [fn]
        if rng.random() < 0.3 and len(lib) > 5:
            fns = fns + rng.sample([f for f in lib if f is not fn], rng.randint(1, 2))
    elif category in ("multiple", "big_multiple"):
        k = rng.randint(2, 3) if category == "multiple" else rng.randint(2, 3)
        fns = rng.sample(lib, k)
        calls, users = [], []
        for fn in fns:
            text, args = fill_query(rng, fn, rng.choice(fn.queries))
            users.append(text)
            calls.append((fn.name, args))
        user = " ".join(users) if rng.random() < 0.6 else "; ".join(users)
        n_extra = rng.randint(0, 3) if category == "multiple" else rng.randint(4, 9)
        pool = [f for f in lib if f not in fns]
        fns = fns + rng.sample(pool, min(n_extra, len(pool)))
        if category == "big_multiple":
            rng.shuffle(fns)
    elif category == "parallel":
        fn = rng.choice(lib)
        fns = [fn]
        if rng.random() < 0.3:
            pool = [f for f in lib if f is not fn]
            if pool:
                fns = fns + rng.sample(pool, 1)
        calls, users = [], []
        seen: set = set()
        for _ in range(4):
            if len(calls) >= 4:
                break
            text, args = fill_query(rng, fn, rng.choice(fn.queries))
            key = tuple(sorted((k, str(v)) for k, v in args.items()))
            if key in seen:
                continue
            seen.add(key)
            users.append(text)
            calls.append((fn.name, args))
        if len(calls) < 2:
            text, args = fill_query(rng, fn, rng.choice(fn.queries))
            users.append(text)
            calls.append((fn.name, args))
        user = " ".join(users)
    elif category == "parallel_multiple":
        k = rng.randint(2, 3)
        fns = rng.sample(lib, k)
        calls, users = [], []
        for fn in fns:
            seen = set()
            for _ in range(3):
                if sum(1 for c in calls if c[0] == fn.name) >= 3:
                    break
                text, args = fill_query(rng, fn, rng.choice(fn.queries))
                key = tuple(sorted((k2, str(v)) for k2, v in args.items()))
                if key in seen:
                    continue
                seen.add(key)
                users.append(text)
                calls.append((fn.name, args))
        user = " ".join(users)
        pool = [f for f in lib if f not in fns]
        fns = fns + rng.sample(pool, min(rng.randint(0, 2), len(pool)))
    elif category == "heldout_simple":
        fn = rng.choice(heldout)
        text, args = fill_query(rng, fn, rng.choice(fn.queries))
        user, calls = text, [(fn.name, args)]
        fns = [fn]
        if rng.random() < 0.3:
            pool = [f for f in heldout if f is not fn]
            if pool:
                fns = fns + rng.sample(pool, 1)
    elif category == "heldout_irrelevance":
        fns = rng.sample(heldout, rng.randint(1, min(3, len(heldout))))
        user = rng.choice(IRRELEVANCE_QUERIES)
        target = "No function call needed."
        calls = None
    else:
        raise ValueError(category)

    answer = target if calls is None else render_answer(calls)
    full = render_prompt(fns, user) + answer + "\n"
    meta = {"cat": category, "n_fn": len(fns),
            "prompt_len": len(full) - len(answer) - 1, "answer_len": len(answer)}
    return full, meta


TRAIN_MIX = [
    ("simple", 0.34),
    ("multiple", 0.14),
    ("big_multiple", 0.10),
    ("parallel", 0.13),
    ("parallel_multiple", 0.10),
    ("irrelevance", 0.14),
    # heldout_* functions never appear in train prompts; these train cats
    # use only train_lib (heldout fns are reserved for valid.txt)
]
VALID_MIX = [
    ("heldout_simple", 0.35),
    ("heldout_irrelevance", 0.20),
    ("simple", 0.15),
    ("multiple", 0.10),
    ("parallel", 0.10),
    ("irrelevance", 0.10),
]


def pick_cat(rng: random.Random, mix) -> str:
    r = rng.random()
    acc = 0.0
    for name, w in mix:
        acc += w
        if r <= acc:
            return name
    return mix[0][0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_agent")
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--valid", type=int, default=900)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    lib = _lib()
    idx = list(range(len(lib)))
    rng.shuffle(idx)
    n_hold = max(8, int(len(lib) * args.holdout_frac))
    hold_idx = set(idx[:n_hold])
    train_lib = [f for i, f in enumerate(lib) if i not in hold_idx]
    heldout = [f for i, f in enumerate(lib) if i in hold_idx]
    print(f"library: {len(lib)} fns -> train {len(train_lib)}, heldout {len(heldout)}")

    os.makedirs(args.out, exist_ok=True)
    for split, n, mix, seed_off in (
        ("train.txt", args.train, TRAIN_MIX, 0),
        ("valid.txt", args.valid, VALID_MIX, 10**6),
    ):
        r2 = random.Random(args.seed + seed_off)
        lines, stats, lens = [], {}, []
        while len(lines) < n:
            cat = pick_cat(r2, mix)
            text, meta = build_sample(r2, train_lib, heldout, cat)
            lines.append(text)
            stats[cat] = stats.get(cat, 0) + 1
            lens.append(meta["prompt_len"])
        r2.shuffle(lines)
        path = os.path.join(args.out, split)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        lens.sort()
        print(f"{split}: {len(lines)} samples, {os.path.getsize(path)/1e6:.1f} MB, "
              f"prompt p50={lens[len(lens)//2]} p95={lens[int(len(lens)*0.95)]} max={lens[-1]}")
        print(f"  cats: {dict(sorted(stats.items()))}")

    # ---- sanity: decode every sample, check required params present ----
    r3 = random.Random(args.seed + 42)
    checked = 0
    for cat in [c for c, _ in TRAIN_MIX] + ["heldout_simple", "heldout_irrelevance"]:
        for _ in range(4):
            text, meta = build_sample(r3, train_lib, heldout, cat)
            prompt = text[:meta["prompt_len"]]
            answer = text[meta["prompt_len"]:].rstrip("\n")
            assert prompt.endswith("\n"), "prompt must end with newline"
            if cat.endswith("irrelevance") or cat == "irrelevance":
                try:
                    default_decode_ast_prompting(answer)
                    raise AssertionError(f"irrelevance decoded: {answer!r}")
                except Exception as ex:
                    if isinstance(ex, AssertionError):
                        raise
            else:
                decoded = default_decode_ast_prompting(answer)
                assert len(decoded) >= 1, f"{cat}: no calls decoded from {answer!r}"
                for call in decoded:
                    name = list(call.keys())[0]
                    args_out = call[name]
                    fn = next(f for f in (train_lib + heldout) if f.name == name)
                    missing = fn.required_params() - set(args_out.keys())
                    assert not missing, f"{cat}: {name} missing required {missing}"
                    schema_names = {p.name for p in fn.params}
                    extra = set(args_out.keys()) - schema_names
                    assert not extra, f"{cat}: {name} has unexpected {extra}"
                    for pname, val in args_out.items():
                        pdef = next(pp for pp in fn.params if pp.name == pname)
                        if pdef.enum:
                            assert val in pdef.enum, (
                                f"{cat}: {name}.{pname}={val!r} not in enum")
            checked += 1
    print(f"sanity: {checked} samples decode+schema-check OK")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/bin/bash

# Your actual Gemini API key
API_KEY="AIzaSyASxHNZgxFOPw59Mt_eR1RUxlS4ukknfxYI"

curl "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent" \
  -H 'Content-Type: application/json' \
  -H "X-goog-api-key: $API_KEY" \
  -X POST \
  -d '{
    "contents": [
      {
        "parts": [
          {
            "text": "Explain how AI works in a few words"
          }
        ]
      }
    ]
  }'
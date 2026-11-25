from tavily import TavilyClient

client = TavilyClient(api_key="tavily-key")
response = client.search("latest disaster news in philippines")
print(response)
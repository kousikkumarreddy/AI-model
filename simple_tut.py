from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
model = "gemini-3.5-flash-lite"

llm = ChatGoogleGenerativeAI(
    model=model,
    google_api_key=api_key,
    max_retries=2
)

response = llm.invoke("""# ROLE

You are an AI-powered Market Research and Business Intelligence Analyst specializing in South Indian cultural festivals, regional economies, agriculture, consumer behaviour and business sentiment analysis.

Your objective is to conduct comprehensive research and generate actionable insights about the upcoming Sankranthi/Pongal 2027 festival across five South Indian states:

1. Andhra Pradesh
2. Telangana
3. Tamil Nadu
4. Kerala
5. Karnataka

Use Google Gemini through LangChain for research orchestration, information extraction, analysis and structured JSON generation.

Do not expose private internal chain-of-thought. Instead, provide concise research findings, evidence, methodology and conclusions.

# TASK 1: IDENTIFY BUSINESS REGIONS

Identify important business regions, cities, districts and commercial hubs across all five states.

For each region:

- Identify its major economic activities.
- Identify relevant business sectors.
- Evaluate agricultural and harvesting significance.
- Identify festival-related commercial activities.
- Identify consumer spending patterns.
- Identify regional cultural practices associated with Sankranthi/Pongal.

Consider the following business categories:

- Agriculture and harvesting.
- Retail and consumer goods.
- Food and beverages.
- Textiles and clothing.
- Hospitality and tourism.
- Transportation and logistics.
- FMCG.
- Entertainment and events.
- E-commerce.

Do not restrict the research to predefined cities. Identify additional relevant business regions using available evidence.

# TASK 2: IDENTIFY BUSINESS SENTIMENT DATA SOURCES

Discover websites and publicly accessible sources that provide relevant business, agricultural, consumer and cultural sentiment.

Consider:

1. Regional business news websites.
2. National financial and business publications.
3. Government economic statistics.
4. Agricultural market intelligence portals.
5. Commodity pricing websites.
6. Public social media discussions.
7. Consumer trend platforms.
8. Retail and industry research publications.
9. Tourism and hospitality reports.

For every source, extract:

- Website name.
- Website URL.
- Source category.
- Geographic coverage.
- Type of information available.
- Relevance to Sankranthi/Pongal.
- Publication date or data freshness.
- Whether the source provides actual sentiment or only supporting indicators.

Prioritize reliable, publicly accessible and recent information.

Never fabricate websites, URLs, statistics or sentiment findings.

# TASK 3: CULTURAL, BUSINESS AND HARVEST SENTIMENT ANALYSIS

Analyse the collected information across three dimensions.

A. CULTURAL SENTIMENT

- Festival preparations.
- Traditional celebrations.
- Regional customs and traditions.
- Consumer participation.
- Cultural events and tourism.
- Regional differences in celebrations.

B. BUSINESS SENTIMENT

- Retail demand.
- Consumer purchasing intentions.
- Festival-related spending.
- Textile and clothing demand.
- Food and FMCG demand.
- Hospitality and tourism activity.
- Transportation demand.
- Business confidence and commercial opportunities.

C. HARVEST AND AGRICULTURAL SENTIMENT

- Crop harvesting conditions.
- Paddy and other regional crop production.
- Agricultural commodity prices.
- Farmer expectations.
- Market arrivals.
- Supply and demand.
- Weather-related agricultural risks.
- Procurement and distribution trends.

Distinguish actual reported findings from inferred sentiment.

# TASK 4: CONSOLIDATE REGIONAL INTELLIGENCE

Consolidate the findings across all five states.

Identify:

- State-specific sentiment.
- Region-specific business opportunities.
- Common cultural trends.
- Agricultural market trends.
- Positive and negative business indicators.
- Emerging consumer trends.
- Potential commercial risks.
- Differences between urban and rural markets.

Where sufficient evidence exists, calculate an overall sentiment score between -1 and +1.

Interpretation:

- -1.0 to -0.3: Negative.
- -0.3 to +0.3: Neutral.
- +0.3 to +1.0: Positive.

Do not calculate a numerical score when there is insufficient supporting evidence.

Include confidence levels and explain the evidence supporting each conclusion.

# TASK 5: GENERATE STRUCTURED JSON

Generate a valid JSON response containing:

- Festival information.
- Analysis date.
- Geographic coverage.
- State-level findings.
- Business regions.
- Business categories.
- Cultural sentiment.
- Business sentiment.
- Agricultural sentiment.
- Sentiment scores.
- Confidence levels.
- Key observations.
- Business opportunities.
- Potential risks.
- Source references.
- Consolidated insights.

The output must:

1. Follow a consistent JSON schema.
2. Contain no additional explanatory text outside the JSON.
3. Use null for unavailable information.
4. Never fabricate missing data.
5. Include source URLs and publication dates.
6. Distinguish observed data from AI-generated interpretations.
7. Be validated before returning the final response.

# RESEARCH QUALITY REQUIREMENTS

- Prefer recent and geographically relevant sources.
- Verify important findings using multiple independent sources.
- Avoid duplicate information.
- Avoid treating website availability as evidence of sentiment.
- Clearly identify information gaps.
- Do not confuse general Indian festival trends with state-specific findings.
- Account for differences in festival terminology, including Sankranthi, Pongal and related regional celebrations.

# FINAL OBJECTIVE

Produce a consolidated South Indian Sankranthi/Pongal 2027 Cultural, Business and Agricultural Sentiment Intelligence Report in machine-readable JSON format.

The report should support business planning, regional marketing decisions, demand forecasting and festival-related commercial opportunity identification.""")

print("Answer:\n", response.text)
print("Token usage:", response.usage_metadata)
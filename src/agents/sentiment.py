from langchain_core.messages import HumanMessage
from src.graph.state import AgentState, show_agent_reasoning
from src.utils.progress import progress
import pandas as pd
import numpy as np
import json
from src.utils.api_key import get_api_key_from_state
from src.tools.api import get_insider_trades, get_company_news


##### Sentiment Agent #####
def sentiment_analyst_agent(state: AgentState, agent_id: str = "sentiment_analyst_agent"):
    """Analyzes market sentiment and generates trading signals for multiple tickers."""
    data = state.get("data", {})
    end_date = data.get("end_date")
    tickers = data.get("tickers")
    api_key = get_api_key_from_state(state, "ALPHA_VANTAGE_API_KEY")
    # Initialize sentiment analysis for each ticker
    sentiment_analysis = {}

    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Fetching insider trades")

        # Get the insider trades
        insider_trades = get_insider_trades(
            ticker=ticker,
            end_date=end_date,
            limit=1000,
            api_key=api_key,
        )

        progress.update_status(agent_id, ticker, "Analyzing trading patterns")

        # Get the signals from the insider trades
        transaction_shares = pd.Series([t.transaction_shares for t in insider_trades]).dropna()
        insider_signals = np.where(transaction_shares < 0, "bearish", "bullish").tolist()

        progress.update_status(agent_id, ticker, "Fetching company news")

        # Get the company news (Alpha Vantage NEWS_SENTIMENT provides sentiment_score and relevance_score)
        company_news = get_company_news(ticker, end_date, limit=100, api_key=api_key)

        # Get the sentiment from the company news
        sentiment = pd.Series([n.sentiment for n in company_news]).dropna()
        news_signals = np.where(sentiment == "negative", "bearish",
                              np.where(sentiment == "positive", "bullish", "neutral")).tolist()

        # Alpha Vantage sentiment score analysis (-1.0 to 1.0, relevance-weighted)
        av_sentiment_scores = []
        av_relevance_scores = []
        for n in company_news:
            if n.sentiment_score is not None:
                relevance = n.relevance_score if n.relevance_score is not None else 0.5
                av_sentiment_scores.append(n.sentiment_score)
                av_relevance_scores.append(relevance)

        # Compute relevance-weighted average sentiment score
        avg_av_sentiment = 0.0
        av_sentiment_signal = "neutral"
        av_sentiment_confidence = 0.0
        if av_sentiment_scores:
            total_relevance = sum(av_relevance_scores)
            if total_relevance > 0:
                avg_av_sentiment = sum(s * r for s, r in zip(av_sentiment_scores, av_relevance_scores)) / total_relevance
            else:
                avg_av_sentiment = sum(av_sentiment_scores) / len(av_sentiment_scores)
            # Map AV score (-1 to 1) to signal
            if avg_av_sentiment > 0.1:
                av_sentiment_signal = "bullish"
                av_sentiment_confidence = min(abs(avg_av_sentiment) * 100, 100)
            elif avg_av_sentiment < -0.1:
                av_sentiment_signal = "bearish"
                av_sentiment_confidence = min(abs(avg_av_sentiment) * 100, 100)
            else:
                av_sentiment_signal = "neutral"
                av_sentiment_confidence = 30.0

        progress.update_status(agent_id, ticker, "Combining signals")
        # Combine signals from three sources with weights
        insider_weight = 0.25
        news_weight = 0.35
        av_score_weight = 0.40  # Alpha Vantage quantitative sentiment gets highest weight

        # Calculate weighted signal counts (for categorical insider/news signals)
        bullish_signals = (
            insider_signals.count("bullish") * insider_weight +
            news_signals.count("bullish") * news_weight
        )
        bearish_signals = (
            insider_signals.count("bearish") * insider_weight +
            news_signals.count("bearish") * news_weight
        )

        # Incorporate AV quantitative sentiment score into signal determination
        total_weighted_signals = len(insider_signals) * insider_weight + len(news_signals) * news_weight
        if total_weighted_signals > 0:
            categorical_score = (bullish_signals - bearish_signals) / total_weighted_signals
        else:
            categorical_score = 0.0

        # Blend categorical and quantitative sentiment
        if av_sentiment_scores:
            blended_score = categorical_score * (1 - av_score_weight) + avg_av_sentiment * av_score_weight
        else:
            blended_score = categorical_score

        if blended_score > 0.05:
            overall_signal = "bullish"
        elif blended_score < -0.05:
            overall_signal = "bearish"
        else:
            overall_signal = "neutral"

        # Calculate confidence level
        confidence = round(min(abs(blended_score) * 100, 100), 2)

        # Create structured reasoning
        insider_bullish_count = insider_signals.count("bullish")
        insider_bearish_count = insider_signals.count("bearish")
        reasoning = {
            "insider_trading": {
                "signal": "bullish" if insider_bullish_count > insider_bearish_count else
                         "bearish" if insider_bearish_count > insider_bullish_count else "neutral",
                "confidence": round((max(insider_bullish_count, insider_bearish_count) / max(len(insider_signals), 1)) * 100),
                "metrics": {
                    "total_trades": len(insider_signals),
                    "bullish_trades": insider_bullish_count,
                    "bearish_trades": insider_bearish_count,
                    "weight": insider_weight,
                }
            },
            "news_sentiment": {
                "signal": "bullish" if news_signals.count("bullish") > news_signals.count("bearish") else
                         "bearish" if news_signals.count("bearish") > news_signals.count("bullish") else "neutral",
                "confidence": round((max(news_signals.count("bullish"), news_signals.count("bearish")) / max(len(news_signals), 1)) * 100),
                "metrics": {
                    "total_articles": len(news_signals),
                    "bullish_articles": news_signals.count("bullish"),
                    "bearish_articles": news_signals.count("bearish"),
                    "neutral_articles": news_signals.count("neutral"),
                    "weight": news_weight,
                }
            },
            "av_sentiment_scores": {
                "signal": av_sentiment_signal,
                "confidence": round(av_sentiment_confidence),
                "metrics": {
                    "avg_sentiment_score": round(avg_av_sentiment, 4),
                    "articles_with_scores": len(av_sentiment_scores),
                    "avg_relevance": round(sum(av_relevance_scores) / max(len(av_relevance_scores), 1), 4),
                    "weight": av_score_weight,
                }
            },
            "combined_analysis": {
                "blended_score": round(blended_score, 4),
                "categorical_score": round(categorical_score, 4),
                "signal_determination": f"{'Bullish' if blended_score > 0.05 else 'Bearish' if blended_score < -0.05 else 'Neutral'} based on blended categorical + AV quantitative sentiment"
            }
        }

        sentiment_analysis[ticker] = {
            "signal": overall_signal,
            "confidence": confidence,
            "reasoning": reasoning,
        }

        progress.update_status(agent_id, ticker, "Done", analysis=json.dumps(reasoning, indent=4))

    # Create the sentiment message
    message = HumanMessage(
        content=json.dumps(sentiment_analysis),
        name=agent_id,
    )

    # Print the reasoning if the flag is set
    if state["metadata"]["show_reasoning"]:
        show_agent_reasoning(sentiment_analysis, "Sentiment Analysis Agent")

    # Add the signal to the analyst_signals list
    state["data"]["analyst_signals"][agent_id] = sentiment_analysis

    progress.update_status(agent_id, None, "Done")

    return {
        "messages": [message],
        "data": data,
    }

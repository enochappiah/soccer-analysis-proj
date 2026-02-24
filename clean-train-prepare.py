#clean, trains, and prepares player report for agent
import pandas as pd

from soccer_analytics import SoccerAnalyticsTool

def main():
    # Load the Dataset
    # Note: Kaggle datasets usually have 'utf-8' or 'latin-1' encoding
    df = pd.read_csv('players_data-2024_2025.csv', encoding='utf-8')

    tool = SoccerAnalyticsTool()
    clean_df = tool.train(df)

    print(f"Pipeline executed successfully! Rows trained: {len(clean_df)}")


if __name__ == '__main__':
    main()

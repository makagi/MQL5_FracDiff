# Meta-Labeling EA for MT5

This is an Expert Advisor (EA) for MetaTrader 5 that uses a machine learning model (LightGBM) to make trading decisions. The strategy is based on the concept of "Meta-Labeling" as described in financial machine learning literature.

## How It Works

1.  **Primary Signal**: The EA first identifies a potential trading signal using a simple moving average (SMA) crossover strategy.
2.  **Feature Engineering**: It then calculates several advanced features, including Fractional Differentiation, to describe the current market state.
3.  **ML Model Prediction**: These features are fed into a pre-trained LightGBM model (in ONNX format), which predicts the probability of the primary signal being a "successful" trade.
4.  **Trade Execution**: If the model's confidence (probability) is above a certain threshold, the EA enters a trade.
5.  **Exit Logic**: The EA uses a dynamic Stop Loss and Take Profit based on the Average True Range (ATR). It also includes a trailing stop feature to maximize profits.

## Files

*   `MetaLabelingEA.mq5`: The main source code for the Expert Advisor.
*   `train_model.py`: The Python script used to train the LightGBM model.
*   `model.onnx`: The pre-trained machine learning model.

## How to Use

### 1. Installation

1.  Open MetaEditor in your MT5 terminal.
2.  In the Navigator panel, right-click on `Experts` and choose `Open Folder`. This will open the `MQL5/Experts` directory.
3.  Copy `MetaLabelingEA.mq5` into this folder.
4.  Open the main MT5 data folder by going to `File -> Open Data Folder`.
5.  Navigate to the `MQL5/Files` directory.
6.  Copy `model.onnx` into this `Files` folder.
7.  Return to MetaEditor, right-click on the `Experts` folder in the Navigator, and click `Refresh`.
8.  Double-click on `MetaLabelingEA.mq5` to open it, then click `Compile` (or press F7). It should compile without any errors.

### 2. Running the EA

1.  In the MT5 terminal, find `MetaLabelingEA` in the Navigator under the `Expert Advisors` section.
2.  Drag it onto the chart you want to trade on.
3.  In the pop-up window, go to the `Inputs` tab to configure the parameters.
4.  Make sure the `Algo Trading` button is enabled in the MT5 toolbar.
5.  Click `OK`.

## How to Retrain the Model

You can add new features or retrain the model with your own data.

1.  **Modify `train_model.py`**:
    *   To use your own data, replace the dummy data generation part in the `FinancialMLStrategy` class constructor with your own data loading logic (e.g., `pd.read_csv(...)`). The data should be a DataFrame with `Close`, `High`, and `Low` columns.
    *   To add new features, add them in the `feature_engineering` method. **Important**: You must also implement the exact same feature calculation in the `CalculateFeatures` function in `MetaLabelingEA.mq5`.
2.  **Install Dependencies**:
    ```bash
    pip install numpy pandas lightgbm onnxmltools
    ```
3.  **Run the script**:
    ```bash
    python train_model.py
    ```
4.  **Update the Model**: A new `model.onnx` file will be generated. Copy this new file to your `MQL5/Files` folder, replacing the old one.
5.  **Restart the EA**: Restart the EA on your MT5 chart to load the new model.

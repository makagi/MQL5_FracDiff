//+------------------------------------------------------------------+
//|                                              MetaLabelingEA.mq5 |
//|                        Copyright 2023, Your Name (or Company) |
//|                                             https://example.com |
//+------------------------------------------------------------------+
#property copyright "Copyright 2024"
#property link      ""
#property version   "1.00"
#property description "EA that uses a LightGBM model (ONNX) to filter trading signals."
#property description "It's based on the Meta-Labeling concept."

//--- EA Settings
input group           "1. Basic Settings"
input ulong           InpMagicNumber = 12345;      // Magic Number to distinguish trades from this EA
input double          InpLotSize = 0.01;           // Fixed Lot Size for each trade
input uint            InpSlippage = 10;            // Allowed slippage in points
input string          InpOnnxModelFile = "model.onnx"; // ONNX model file (must be in MQL5/Files)

input group           "2. Primary Signal (MA Cross)"
input int             InpSmaShortPeriod = 20;      // Period for the Short-term Moving Average
input int             InpSmaLongPeriod = 60;       // Period for the Long-term Moving Average

input group           "3. Feature Engineering"
input double          InpFracDiff_d = 0.4;         // 'd' parameter for Fractional Differentiation. Should match the value used in Python.
input int             InpFracVolPeriod = 20;       // Period for Volatility of FracDiff series. Should match Python.
input int             InpFracMomPeriod = 1;        // Period for Momentum of FracDiff series. Should match Python.

input group           "4. ML Entry & Exit Logic"
input double          InpEntryThreshold = 0.6;     // Probability threshold (0.0 to 1.0) to enter a trade
input int             InpAtrPeriod = 14;           // ATR period for calculating SL/TP
input double          InpProfitTakeMultiplier = 1.5; // Multiplier for ATR to set Take Profit
input double          InpStopLossMultiplier = 1.0;   // Multiplier for ATR to set Stop Loss
input bool            InpUseConfidenceScaling = true; // Enable/Disable dynamic SL/TP scaling
input double          InpConfidenceLevel = 0.8;    // Probability level to activate scaling
input double          InpScalingFactor = 0.5;      // e.g., 0.5 = 50% wider TP and 50% tighter SL

input group           "5. Trailing Stop"
input int             InpTrailingStop = 50;        // Trailing stop in points (0 = disabled)


//--- Indicator Handles
int ExtSmaShortHandle;
int ExtSmaLongHandle;
int ExtAtrHandle;

//--- Buffers for calculated values
double ExtSmaShortBuffer[];
double ExtSmaLongBuffer[];
double ExtAtrBuffer[];
double ExtCloseFracBuffer[];
double ExtFracVolBuffer[];
double ExtFracMomBuffer[];

//--- Weights for Fractional Differentiation
double ExtFracWeights[];

//--- ONNX Runtime
long   OnnxSessionHandle;
string OnnxInputName;
string OnnxOutputName;

//+------------------------------------------------------------------+
//| EA Initialization function                                       |
//| Called once when the EA is first loaded.                         |
//| Handles loading indicators, pre-calculating weights, and         |
//| loading the ONNX model.                                          |
//+------------------------------------------------------------------+
// Helper function to get weights for Fractional Differentiation
void GetWeights(double d, int size, double &weights[])
{
   ArrayResize(weights, size);
   weights[0] = 1.0;
   for(int k = 1; k < size; k++)
   {
      weights[k] = -weights[k - 1] * (d - k + 1) / k;
   }
   // Reverse the array for convolution
   ArrayReverse(weights);
}

int OnInit()
{
   //--- Initialize indicator handles
   ExtSmaShortHandle = iMA(_Symbol, _Period, InpSmaShortPeriod, 0, MODE_SMA, PRICE_CLOSE);
   if(ExtSmaShortHandle == INVALID_HANDLE)
   {
      printf("Error creating short SMA indicator");
      return(INIT_FAILED);
   }

   ExtSmaLongHandle = iMA(_Symbol, _Period, InpSmaLongPeriod, 0, MODE_SMA, PRICE_CLOSE);
   if(ExtSmaLongHandle == INVALID_HANDLE)
   {
      printf("Error creating long SMA indicator");
      return(INIT_FAILED);
   }

   ExtAtrHandle = iATR(_Symbol, _Period, InpAtrPeriod);
   if(ExtAtrHandle == INVALID_HANDLE)
   {
      printf("Error creating ATR indicator");
      return(INIT_FAILED);
   }

   //--- Prepare buffers
   ArraySetAsSeries(ExtSmaShortBuffer, true);
   ArraySetAsSeries(ExtSmaLongBuffer, true);
   ArraySetAsSeries(ExtAtrBuffer, true);
   ArraySetAsSeries(ExtCloseFracBuffer, true);
   ArraySetAsSeries(ExtFracVolBuffer, true);
   ArraySetAsSeries(ExtFracMomBuffer, true);

   //--- Pre-calculate weights for FracDiff
   // We need enough historical data for the longest calculation (SMA Long + Frac Volatility)
   int historyNeeded = InpSmaLongPeriod + InpFracVolPeriod + 10; // Add some buffer
   GetWeights(InpFracDiff_d, historyNeeded, ExtFracWeights);

   //--- Initialize ONNX Runtime session
   OnnxSessionHandle = OnnxCreateSession(InpOnnxModelFile);
   if(OnnxSessionHandle == INVALID_HANDLE)
     {
      printf("Failed to create ONNX session. Error code: %d. Make sure '%s' is in the MQL5/Files folder.", GetLastError(), InpOnnxModelFile);
      return(INIT_FAILED);
     }

   // Get input and output names
   OnnxInputName = OnnxGetInputName(OnnxSessionHandle, 0);
   if(OnnxInputName == NULL)
     {
      printf("OnnxGetInputName failed. Error: %d", GetLastError());
      OnnxReleaseSession(OnnxSessionHandle);
      return(INIT_FAILED);
     }
   OnnxOutputName = OnnxGetOutputName(OnnxSessionHandle, 0);
   if(OnnxOutputName == NULL)
     {
      printf("OnnxGetOutputName failed. Error: %d", GetLastError());
      OnnxReleaseSession(OnnxSessionHandle);
      return(INIT_FAILED);
     }

   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Feature Calculation                                              |
//| Replicates the feature engineering from the Python script.       |
//| Calculates SMAs, Fractional Differentiation, Volatility, and     |
//| Momentum for a given bar.                                        |
//+------------------------------------------------------------------+
bool CalculateFeatures(int shift)
{
   // We need to calculate for the bar at 'shift' and have enough history before it.
   // The amount of history needed is determined by the longest lookback period.
   int historyNeeded = InpSmaLongPeriod + InpFracVolPeriod + 5; // Safety margin

   if(Bars(_Symbol, _Period) < historyNeeded)
   {
      Print("Not enough bars for feature calculation. Bars: ", Bars(_Symbol, _Period), ", Needed: ", historyNeeded);
      return false;
   }

   //--- 1. Copy standard indicator values ---
   // We need 1 value at the specified shift
   if(CopyBuffer(ExtSmaShortHandle, 0, shift, 1, ExtSmaShortBuffer) != 1 ||
      CopyBuffer(ExtSmaLongHandle, 0, shift, 1, ExtSmaLongBuffer) != 1 ||
      CopyBuffer(ExtAtrHandle, 0, shift, 1, ExtAtrBuffer) != 1)
   {
      Print("Error copying indicator buffers.");
      return false;
   }

   //--- 2. Calculate Fractional Differentiation (Close_Frac) ---
   // To calculate FracDiff for a single point, we need a history of Close prices
   int weightsSize = ArraySize(ExtFracWeights);

   // History needed for Frac_Vol and Frac_Mom calculations
   int fracHistoryNeeded = InpFracVolPeriod + InpFracMomPeriod;

   // Total close prices to copy: weightsSize for the latest FracDiff, plus fracHistoryNeeded for the past ones.
   int closeHistoryToCopy = weightsSize + fracHistoryNeeded;

   double closePrices[];
   if(CopyClose(_Symbol, _Period, shift, closeHistoryToCopy, closePrices) != closeHistoryToCopy)
   {
       Print("Error copying close prices for features. Needed ", closeHistoryToCopy);
       return false;
   }
   ArraySetAsSeries(closePrices, true);

   // Calculate a small history of FracDiff values needed for Vol and Mom
   double fracDiffHistory[];
   ArrayResize(fracDiffHistory, fracHistoryNeeded + 1);
   ArraySetAsSeries(fracDiffHistory, true);

   for(int j = 0; j <= fracHistoryNeeded; j++)
   {
       double fracDiffValue = 0;
       for(int i = 0; i < weightsSize; i++)
       {
           // We slide the window over the closePrices array
           fracDiffValue += ExtFracWeights[i] * closePrices[i + j];
       }
       fracDiffHistory[j] = fracDiffValue;
   }

   // The latest value is our main feature
   ExtCloseFracBuffer[0] = fracDiffHistory[0];

   //--- 3. Calculate Frac_Vol (Standard Deviation of Close_Frac) ---
   double sum = 0;
   for(int i = 0; i < InpFracVolPeriod; i++)
   {
      sum += fracDiffHistory[i];
   }
   double mean = sum / InpFracVolPeriod;

   double stdDevSum = 0;
   for(int i = 0; i < InpFracVolPeriod; i++)
   {
      stdDevSum += MathPow(fracDiffHistory[i] - mean, 2);
   }
   ExtFracVolBuffer[0] = MathSqrt(stdDevSum / InpFracVolPeriod);

   //--- 4. Calculate Frac_Mom (Difference of Close_Frac) ---
   ExtFracMomBuffer[0] = fracDiffHistory[0] - fracDiffHistory[InpFracMomPeriod];

   return true;
}
//+------------------------------------------------------------------+
//| EA Deinitialization function                                     |
//| Called when the EA is being unloaded. Releases resources.        |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   //--- Release ONNX session
   if(OnnxSessionHandle != INVALID_HANDLE)
     {
      OnnxReleaseSession(OnnxSessionHandle);
     }

   //--- Release indicator handles
   IndicatorRelease(ExtSmaShortHandle);
   IndicatorRelease(ExtSmaLongHandle);
   IndicatorRelease(ExtAtrHandle);
}
//+------------------------------------------------------------------+
//| EA Tick function                                                 |
//| Called on every new price tick. Main logic loop.                 |
//+------------------------------------------------------------------+

void OnTick()
{
   //--- Trailing Stop should be checked on every tick ---
   CheckTrailingStop();

   //--- Check for new bar
   static datetime lastBarTime = 0;
   datetime currentBarTime = (datetime)SeriesInfoInteger(_Symbol, _Period, SERIES_LASTBAR_DATE);

   if(currentBarTime > lastBarTime)
   {
      lastBarTime = currentBarTime;

      // Calculate features for the most recently closed bar (shift=1)
      if(!CalculateFeatures(1))
      {
         // Not enough history or other error
         return;
      }

      // --- TRADING LOGIC WILL GO HERE ---
      // Check for primary signal (MA Cross) on the last closed bar

      // Get last 2 values of SMAs to check for a cross
      double sma_short_buffer[2], sma_long_buffer[2];
      if(CopyBuffer(ExtSmaShortHandle, 0, 1, 2, sma_short_buffer) != 2 ||
         CopyBuffer(ExtSmaLongHandle, 0, 1, 2, sma_long_buffer) != 2)
      {
         Print("Error copying SMA buffers for cross check.");
         return;
      }
      // sma_short_buffer[0] is the most recent closed bar (shift 1)
      // sma_short_buffer[1] is the bar before that (shift 2)

      int signal = 0; // 1 for Buy, -1 for Sell

      // Golden Cross (shifted bar 1 is above, shifted bar 2 was below)
      if(sma_short_buffer[0] > sma_long_buffer[0] && sma_short_buffer[1] <= sma_long_buffer[1])
      {
         signal = 1;
      }
      // Dead Cross (shifted bar 1 is below, shifted bar 2 was above)
      else if(sma_short_buffer[0] < sma_long_buffer[0] && sma_short_buffer[1] >= sma_long_buffer[1])
      {
         signal = -1;
      }

      // If we have a primary signal, ask the ML model
      if(signal != 0)
      {
         // Prepare input tensor for ONNX model
         float input_data[3]; // 3 features: Close_Frac, Frac_Vol, Frac_Mom
         input_data[0] = (float)ExtCloseFracBuffer[0];
         input_data[1] = (float)ExtFracVolBuffer[0];
         input_data[2] = (float)ExtFracMomBuffer[0];

         long input_dims[] = {1, 3}; // Batch size = 1, Number of features = 3

         // Run inference
         float output_data[2]; // Output probabilities for 2 classes (0 and 1)
         long output_dims[2];

         // OnnxRun requires input/output names as arrays
         string input_names[1];
         input_names[0] = OnnxInputName;
         string output_names[1];
         output_names[0] = OnnxOutputName;

         if(OnnxRun(OnnxSessionHandle, input_names, input_data, input_dims, 2, output_names, output_data, output_dims, 2))
         {
            // predict_proba output is ordered by class: [prob_for_class_0, prob_for_class_1]
            // In our Python script, class 1 means "success", so we take the second element.
            float success_probability = output_data[1];

            PrintFormat("Signal: %d, ML Success Probability: %.4f", signal, success_probability);

            if(success_probability > InpEntryThreshold)
            {
               ExecuteTrade(signal, success_probability);
            }
         }
         else
         {
            Print("OnnxRun failed. Error: ", GetLastError());
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Trade Execution                                                  |
//| Opens a new trade with SL/TP calculated based on ATR and         |
//| the model's prediction probability.                              |
//+------------------------------------------------------------------+
void ExecuteTrade(int signal, float probability)
{
    MqlTradeRequest request;
    MqlTradeResult result;
    ZeroMemory(request);
    ZeroMemory(result);

    request.action = TRADE_ACTION_DEAL;
    request.symbol = _Symbol;
    request.volume = InpLotSize;
    request.magic = InpMagicNumber;
    request.slippage = InpSlippage;
    request.deviation = InpSlippage;
    request.type_filling = ORDER_FILLING_FOK;

    double price = 0;

    if(signal == 1) // Buy
    {
        request.type = ORDER_TYPE_BUY;
        price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
    }
    else if(signal == -1) // Sell
    {
        request.type = ORDER_TYPE_SELL;
        price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
    }
    else
    {
        return; // No valid signal
    }

    request.price = NormalizeDouble(price, _Digits);

    // --- Calculate SL/TP based on ATR and Confidence ---
    double atr_value = ExtAtrBuffer[0];
    double sl_distance = atr_value * InpStopLossMultiplier;
    double tp_distance = atr_value * InpProfitTakeMultiplier;

    // Scale SL/TP based on model's confidence
    if(InpUseConfidenceScaling && probability > InpConfidenceLevel)
    {
        sl_distance *= (1.0 - InpScalingFactor); // Tighter Stop Loss
        tp_distance *= (1.0 + InpScalingFactor); // Wider Take Profit
        PrintFormat("Confidence scaling applied. Original SL/TP dist: %.5f/%.5f, New SL/TP dist: %.5f/%.5f",
                    atr_value * InpStopLossMultiplier, atr_value * InpProfitTakeMultiplier, sl_distance, tp_distance);
    }

    if(signal == 1) // Buy
    {
        request.sl = NormalizeDouble(price - sl_distance, _Digits);
        request.tp = NormalizeDouble(price + tp_distance, _Digits);
    }
    else // Sell
    {
        request.sl = NormalizeDouble(price + sl_distance, _Digits);
        request.tp = NormalizeDouble(price - tp_distance, _Digits);
    }

    // Ensure SL/TP are not zero if distances are too small
    if (request.sl == request.price) request.sl = 0;
    if (request.tp == request.price) request.tp = 0;


    if(!OrderSend(request, result))
    {
        PrintFormat("OrderSend error %d", GetLastError());
    }
}

//+------------------------------------------------------------------+
//| Check and apply trailing stop loss                               |
//+------------------------------------------------------------------+
void CheckTrailingStop()
{
    if(InpTrailingStop <= 0)
        return;

    for(int i = PositionsTotal() - 1; i >= 0; i--)
    {
        ulong ticket = PositionGetTicket(i);
        if(PositionGetInteger(POSITION_MAGIC) == InpMagicNumber && PositionGetString(POSITION_SYMBOL) == _Symbol)
        {
            double open_price = PositionGetDouble(POSITION_PRICE_OPEN);
            double current_sl = PositionGetDouble(POSITION_SL);
            double trailing_stop_pips = InpTrailingStop * _Point;

            if(PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY)
            {
                double current_price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
                double new_sl = current_price - trailing_stop_pips;

                if(new_sl > open_price && (new_sl > current_sl || current_sl == 0))
                {
                    ModifyPosition(ticket, new_sl, PositionGetDouble(POSITION_TP));
                }
            }
            else // SELL
            {
                double current_price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
                double new_sl = current_price + trailing_stop_pips;

                if(new_sl < open_price && (new_sl < current_sl || current_sl == 0))
                {
                    ModifyPosition(ticket, new_sl, PositionGetDouble(POSITION_TP));
                }
            }
        }
    }
}

//+------------------------------------------------------------------+
//| Helper to modify an existing position's SL/TP                    |
//+------------------------------------------------------------------+
void ModifyPosition(ulong ticket, double sl, double tp)
{
    MqlTradeRequest request;
    MqlTradeResult result;
    ZeroMemory(request);
    ZeroMemory(result);

    request.action = TRADE_ACTION_SLTP;
    request.position = ticket;
    request.sl = NormalizeDouble(sl, _Digits);
    request.tp = NormalizeDouble(tp, _Digits);

    if(!OrderSend(request, result))
    {
        PrintFormat("OrderModify error %d for ticket #%d", GetLastError(), ticket);
    }
}
//+------------------------------------------------------------------+

Needed python packages:
numpy
requests
datetime
pandas
matplotlib
statsmodels
yfinance
+ Dependencies for these packages

oneliner for setup in project directory:
python -m venv .venv; source .venv/bin/activate; pip install requests datetime pandas matplotlib statsmodels yfinance numpy

Note on universe:
As I have limited myself to free data, I am using yahoo finance through yfinance.
Yahoo finance delists (and deletes the history) of failed or acquired banks.
The universe is therefore heavily influenced by survivorship bias. This should be taken
into account when evaluating the results, not especially that most profit is generated
from periods of high volitility.

Note on .data/:
The data is attempted to be read if the folder exists.
When chaning the universe in settings delete the folder and the data will be downloaded.
If you do not delete the folder the program will continue to run stale data.
Any days where any ticker is missing data is deleted. Therefore, you should double check that
any new tickers have not been included, as they essentially wipes out the history of the ticker universe
until the new ticker(s) price history starts.

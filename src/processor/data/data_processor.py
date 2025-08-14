from src.logging.config_log import error_log,debug_log
from dotenv import load_dotenv

load_dotenv(override=True)

#text handler
def text_preprocessor(df,request_id):
    try:
        debug_log("function started","text_preprocessor",request_id)
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","text_preprocessor",request_id)

#image handler
def image_preprocess(df,request_id):
    try:
        debug_log("function started","image_preprocess",request_id)
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","image_preprocess",request_id)

#table handler
def dataframe_preprocess(df,request_id):
    try:
        debug_log("function started","dataframe_preprocess",request_id)
        # Remove leading and trailing spaces from column names
        df.columns = df.columns.str.strip()
        # Convert column names to lowercase
        df.columns = df.columns.str.lower()
        return df
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","dataframe_preprocess",request_id)
        return df
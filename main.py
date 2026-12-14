##import pandas  as lib
import pandas as pd


#raw data file path 
path="C:/Users/Ayyanar.R/OneDrive/Desktop/health_project/raw_data/Health_Insurance.xlsx"

#raed excel file use pandas

raw=pd.read_excel(path)
project_data=pd.DataFrame(raw)
# print(project_data)

# find the shape the raw data

# print(project_data.shape)

#(1224, 8) raw data shape 

# find datatype by each cloumn

# print(project_data.dtypes)
# ##age            float64
# sex                str
# bmi             object
# children       float64
# smoker             str
# region             str
# charges         object
# dtype: object

#the cloumn data type change obj

#remove duplicate value in data
print(project_data.duplicated().sum())
#24 duplicate value
project_data.drop_duplicates(inplace=True)
# print(project_data.duplicated().sum())
# isnull value find

# print(project_data.isnull().sum())

# customer_id     0
# age            21
# sex            30
# bmi            43
# children       24
# smoker         34
# region         37
# charges        21
# dtype: int64

#remove isnull value in data 
#describe the data

# print(round(project_data.describe(include='all'),0))

# proper formate to change
project_data['sex']=project_data['sex'].str.strip().str.lower()

project_data['sex']=project_data['sex'].replace('f','female')
project_data['sex']=project_data['sex'].replace('m','male')

project_data['smoker']=project_data['smoker'].str.strip().str.lower()
project_data['smoker']=project_data['smoker'].replace('n','no')
project_data['smoker']=project_data['smoker'].replace('y','yes')
project_data['smoker'].dropna()
print(round(project_data.describe(include='all'),0))
project_data['region'] = (
    project_data['region']
    .str.strip()
    .str.lower()
    .replace({
        'north west': 'northwest',
        'north-east': 'northeast'
    })
)

project_data['region'] = project_data['region'].replace({
    'North West': 'northwest',
    'north-east': 'northeast',
    'SOUTHEAST': 'southeast',
    ' SouthWest ': 'southwest'
})

print('isnull',project_data['region'].unique())

print(project_data)
print(project_data.describe(include='all'))
# isnull=project_data['region'].isnull().sum()
project_data['bmi'] = pd.to_numeric(project_data['bmi'], errors='coerce')
project_data['charges'] = pd.to_numeric(project_data['charges'], errors='coerce')
project_data.dropna(inplace=True)
print(project_data.isnull().sum())
print(project_data.shape)
print(project_data.dtypes)


clean_path="C:/Users/Ayyanar.R/OneDrive/Desktop/health_project/clean_data/project_clean_data.xlsx"

project_data.to_excel(clean_path,index=False)
print("clean data saved")
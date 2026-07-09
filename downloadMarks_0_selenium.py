import requests
from tqdm import tqdm
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.select import Select

def log_in(driver):
    

    driver.get("https://www.fantacalcio.it/login")

    title = driver.title

    driver.implicitly_wait(30.0)
    exitAdButton = driver.find_element(by=By.CLASS_NAME, value="qc-cmp2-close-icon")
    exitAdButton.click()
    
    """exitAdButton2 = driver.find_element(by=By.ID , value="pe_close_btn_optin_6")
    exitAdButton2.click()"""
    username_box = driver.find_element(by=By.NAME, value="username")
    password_box = driver.find_element(by=By.NAME, value="password")
    submit_button = driver.find_element(by=By.CSS_SELECTOR, value="button")

    username_box.send_keys("giacTell")
    password_box.send_keys("29Woskxntg.")
    submit_button.click()

    #Aspetta che appaia la pagina home
    driver.implicitly_wait(10.0)

def download_season_data(driver,season):
    giornate = 2 
    driver.get("https://www.fantacalcio.it/voti-fantacalcio-serie-a")

    # Create an object of the Select class
    select_season_element = driver.find_element(By.ID, 'season')
    select_season = Select(select_season_element)
    select_season.select_by_value(season)
    # loop for downloading marks 
    for i in tqdm(range(1,giornate+1)):
        
        select_giornata_element = driver.find_element(By.ID, 'matchweek')
        select_giornata = Select(select_giornata_element)
        select_giornata.select_by_value(str(i))

        pulsante_scarica = driver.find_element(by=By.ID, value="download-control")
        pulsante_scarica.click()
        driver.implicitly_wait(15.0)
# This program will download files of the marks of every day of the specified season
# that belongs to the Serie A championship, from the website fantacalcio.it



#Ask for season ex: 2020-21
print("-----------------------")
print(" Download Season Marks ")
print("-----------------------")

season=input("Write here the season (ex:2020/21):")

print("Logging in Fantacalcio.it")
options = webdriver.ChromeOptions() 
prefs = {"download.default_directory" : "C:\\Users\\tellg\\Documents\\Progetti\\fantaRepo-main\\"+season.replace("/","-")}
options.add_experimental_option("prefs",prefs)

driver = webdriver.Chrome(options=options)
log_in(driver)
download_season_data(driver,season)
driver.quit()

print("FINISHED !!")
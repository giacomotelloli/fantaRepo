import openpyxl
import csv
import numpy as np
import numbers
import pandas as pd
from tqdm import tqdm
class Stagione:
    def __init__(self,anno,giornateTrascorse):
        self.anno=anno
        self.giornateTrascorse=giornateTrascorse

class TimeSuccPlayer:
    def __init__(self,ruolo,nomeGioc,sq,gMax):
        self.nome=nomeGioc
        self.squadra=sq
        self.ruolo=ruolo
        self.listaSucc=np.zeros(gMax)

    def addElem(self,number,pos):
        self.listaSucc[pos-1]=number

#generare listone di oggetti timesuccplayer
dfFile = pd.read_excel("C:\\Users\\tellg\\Documents\\Progetti\\fantaRepo-main\\Statistiche_Fantacalcio_Stagione_2024_25.xlsx",sheet_name='Tutti')

sheet="Tutti"
giornateCamp=38
stagioni=[Stagione("2022-23",38),Stagione("2023-24",38),Stagione("2024-25",38),Stagione("2025-26",2)]

giornateTot=0
giornateTot=sum([s.giornateTrascorse for s in stagioni])
print("Giornate totali considerate:"+str(giornateTot))
Gf=3
Gs=-1
Rp=3
Rs=-3
Rf=3
Au=-2
Amm=-0.5
Esp=-1
Ass=+1
Asf=+1
pesiModificatori=[Gf,Gs,Rp,Rs,Rf,Au,Amm,Esp,Ass,Asf]
Listone=[]

def aggiungiFantaVoto(nome,voto,ruolo,giornata):
    for i in range(len(Listone)):
        if Listone[i].nome==nome and Listone[i].ruolo==ruolo:
            Listone[i].addElem(voto,giornata)
            break
    return


for index,row in dfFile.iterrows():
    Listone.append(TimeSuccPlayer(row['R'], row['Nome'],row['Squadra'],giornateTot))

#ciclo principale per aprire i file uno ad uno(indice i)
#per generare un array per ogni giocatore con la successione dei suoi voti


count=0
for s in stagioni:

    for i in tqdm(range(1,s.giornateTrascorse+1)):
        file = openpyxl.load_workbook('C:\\Users\\tellg\\Documents\\Progetti\\fantaRepo-main\\'+s.anno+'\\Voti_Fantacalcio_Stagione_'+s.anno.replace("-","_")+'_Giornata_'+str(i)+'.xlsx')
        sheet = file.worksheets[0]
        # per ogni giocatore nel file calcolo il fantavoto
        # poi lo cerco nel listone e quando lo trovo aggiorno la listasucc nella posizione i
        for row in sheet.iter_rows():
            if row[1].value=="P" or row[1].value=="D" or row[1].value=="C" or row[1].value=="A":
                ruolo=row[1].value
                nome=row[2].value
                if isinstance(row[3].value,numbers.Number):
                    voto=row[3].value
                else:
                    voto=row[3].value.split("*")[0]
                    voto=int(voto)
                for j in range(9):#calcolo il fantavoto accedendo ai valori delle colonne
                    voto=voto + (pesiModificatori[j]*row[4+j].value)
                aggiungiFantaVoto(nome,voto,ruolo,i+count)
        file.close()
       
    count+=38

#alla fine del ciclo principale salvo tutto in un file csv
with open('C:\\Users\\tellg\\Documents\\Progetti\\fantaRepo-main\\voti_time_series\\saving_names.csv', 'w',newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Nome", "Squadra","Ruolo"])

    for i in range(len(Listone)):
        writer.writerow([Listone[i].nome,Listone[i].squadra,Listone[i].ruolo])

with open('C:\\Users\\tellg\\Documents\\Progetti\\fantaRepo-main\\voti_time_series\\saving_marks.csv', 'w',newline='') as file:
    writer = csv.writer(file)

    for i in range(len(Listone)):
        writer.writerow(Listone[i].listaSucc)

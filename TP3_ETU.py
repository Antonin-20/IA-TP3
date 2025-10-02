
import numpy as np
import matplotlib.pyplot as plt
# from fn import norm1, norm2
import os
from sklearn.model_selection import train_test_split
from scipy.stats import multivariate_normal, norm
from PIL import Image
from scipy.optimize import curve_fit

DATA_PATH = 'DATA/'

image_ext = ['.jpg']
images =  [os.path.join(DATA_PATH, f) for f in os.listdir(DATA_PATH) if f.endswith(".jpg")]

X_train=np.empty((0, 2))
y_train=[]
for name in images[0:-4]:
    I= Image.open(name)
    I = I.convert('YCbCr')
    I = np.array(I)
    I=np.reshape(I[:,:,1:3],[I.shape[0]*I.shape[1],2])
    X_train = np.concatenate((X_train, I), axis=0)
    fichier_png= os.path.splitext(name)[0] + ".png"
    GT = Image.open(fichier_png)
    GT = np.array(GT)
    GT=np.reshape(GT[:,:,1]/255,[GT.shape[0]*GT.shape[1]])
    y_train = np.concatenate((y_train, GT), axis=0)


X_test=np.empty((0, 2))
y_test=[]
for name in images[-4:]:
    I= Image.open(name)
    I = I.convert('YCbCr')
    I = np.array(I)
    I=np.reshape(I[:,:,1:3],[I.shape[0]*I.shape[1],2])
    X_test = np.concatenate((X_test, I), axis=0)
    fichier_png= os.path.splitext(name)[0] + ".png"
    GT = Image.open(fichier_png)
    GT = np.array(GT)
    GT=np.reshape(GT[:,:,1]/255,[GT.shape[0]*GT.shape[1]])
    y_test = np.concatenate((y_test, GT), axis=0)

X_train = X_train.astype('float64')
X_test = X_test.astype('float64')

print("train :",np.shape(X_train),"test :",np.shape(X_test))
print(f"La base d'apprentissage est composée de ??? images et la base de test est composée de ??? images.")

X_train, pipo, y_train, pipo = train_test_split(X_train, y_train, train_size=1/1000, random_state=327)
X_test, pipo, y_test, pipo = train_test_split(X_test, y_test, train_size=1/1000, random_state=327)

# #############################################################################

# I.	Chargement et visualisation des données

#Pixel peau
Peau_Train = X_train[np.where(y_train==1),:]
Peau_Train = np.reshape(Peau_Train,(Peau_Train.shape[1],Peau_Train.shape[2] ))
#Pixel non peau
Nonpeau_Train = X_train[np.where(y_train==0),:]
Nonpeau_Train = np.reshape(Nonpeau_Train,(Nonpeau_Train.shape[1],Nonpeau_Train.shape[2] ))

print("Peau_Train :",np.shape(Peau_Train),"Nonpeau_Train",np.shape(Nonpeau_Train))

#plt.plot(Nonpeau_Train[:,0], Nonpeau_Train[:,1], '.b', label='Non peau')
#plt.plot(Peau_Train[:,0], Peau_Train[:,1], '.r', label='Peau')
#plt.legend()
#plt.show()


# II. Modélisation de la vraisemblance des observations par une loi normale 2D avec des dimensions décorrélées

#       a. Estimation de la vraisemblance des observations des pixels de teinte chaire

#on cherche la moyenne et l'écart type des Cb et Cr pour les pixels de peau uniquement.
Cb = Peau_Train[:,0]
Cr = Peau_Train[:,1]
m_Cb = np.mean(Cb)
std_Cb = np.std(Cb)
m_Cr = np.mean(Cr)
std_Cr = np.std(Cr)

print("µ_Cb=",m_Cb,'std_Cb=',std_Cb,'µ_Cr=',m_Cr,'std_Cr=',std_Cr) #faire un affichage propre avec f et {.2f}
print("Les moyennes et écarts types sont des scalaires")

p1 = norm(m_Cb,std_Cb)
p2 = norm(m_Cr, std_Cr)
p_train = p1.pdf(X_train[:,0]) * p2.pdf(X_train[:,1])
p_test = p1.pdf(X_test[:,0]) * p2.pdf(X_test[:,1])
print('p_train',p_train)
print("pour un pixel x donné, p(x|chair) est de dimension 1 (?)")
print(f"Le vecteur p_shape est de dimension {np.shape(p_train)}" )

moy_p_train = np.mean(p_train)                      #valeur seuil utilisée dans un premier temps
print(f"Le seuil est à {moy_p_train}")

#       b. mise en place du classifieur 

#Classification des données avec le seuil moyen
TP = 0
TN = 0
FP = 0
FN = 0
for pixel in Nonpeau_Train :
    valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
    if valeur >= moy_p_train :
        FP += 1
    elif valeur < moy_p_train :
        TN += 1
for pixel in Peau_Train:
        valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
        if valeur >= moy_p_train :
            TP += 1
        elif valeur < moy_p_train :
            FN += 1        
sensibilite = TP / (TP+FN)
specificite = TN / (FP + TN)
taux = (TN+TP)/(TN+TP+FN+FP)
print(f"TP:{TP}, FN:{FN}, FP:{FP}, TN:{TN}")
print(f"Sensibilité = {sensibilite}, Spécificité = {specificite}, taux de reconnaissance = {taux}")

x = np.linspace(0,1,1000)
plt.plot()
#       c. courbe ROC

SEUILS = np.linspace(np.min(p_train), np.max(p_train), 20) #on choisit 20 valeurs de seuil uniformément réparties entre le min et le max de p_train
sensibilites = []
specificites = []
rappels = []
précisions = []
taux_reconnaissance = []
for seuil in SEUILS :
    TP = 0
    TN = 0
    FP = 0
    FN = 0
    for pixel in Nonpeau_Train :
        valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
        if valeur >= seuil :
            FP += 1
        elif valeur < seuil :
            TN += 1
    for pixel in Peau_Train:
            valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
            if valeur >= seuil :
                TP += 1
            elif valeur < seuil :
                FN += 1       

    sensi = TP / (TP+FN) 
    speci = TN / (FP+TN)
    précision = TP / (TP+FP)
    taux = (TN+TP)/(TN+TP+FN+FP)

    sensibilites += [sensi]
    specificites += [speci]
    précisions += [précision]
    rappels += [sensi]                       #sensi = rappel
    taux_reconnaissance += [taux]                                                          

x = np.linspace(0,1,100)
plt.scatter(1-np.array(specificites),np.array(sensibilites),label = 'courbe ROC')
plt.plot(x,-x+1,label = "courbe TPR = TNR")                                  #true positive rate et true negative rate 
plt.xlabel("1 - spécificité")
plt.ylabel("sensibilité")
plt.title("Courbe ROC")
plt.legend()
plt.show()

#le point se fonctionnement est à l'intersection entre ROC et la courbe y = -x+1
#plt.plot(SEUILS,taux_reconnaissance)
#plt.show()
print(f"Le point de fonctionnement est situé entre les points 16 et 17, ce qui correspond aux taux de reconnaissance {taux_reconnaissance[16]*100:.2f}%. ")

SEUIL_OPTI = SEUILS[16]
#       d. classification des pixels de test

#le taux de bonne classification est le rappel, ou sensibilité.
#on récupère les données de test et on les met au format attendu
#Pixel peau
Peau_Test = X_test[np.where(y_test==1),:]
Peau_Test = np.reshape(Peau_Test,(Peau_Test.shape[1],Peau_Test.shape[2] ))
#Pixel non peau
Nonpeau_Test = X_train[np.where(y_test==0),:]
Nonpeau_Test = np.reshape(Nonpeau_Test,(Nonpeau_Test.shape[1],Nonpeau_Test.shape[2] ))

print(np.shape(Peau_Train), np.shape(X_test))

TP = 0
TN = 0
FP = 0
FN = 0
for pixel in Nonpeau_Test :
    valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
    if valeur >= SEUIL_OPTI :
        FP += 1
    elif valeur < SEUIL_OPTI :
        TN += 1
for pixel in Peau_Test:
        valeur = p1.pdf(pixel[0]) * p2.pdf(pixel[1])
        if valeur >= SEUIL_OPTI :
            TP += 1
        elif valeur < SEUIL_OPTI :
            FN += 1   
sensibilite = TP / (TP+FN)
specificite = TN / (FP + TN)
taux = (TN+TP)/(TN+TP+FN+FP)

print(f"Taux de bonne classification sur les données de test ={sensibilite}")


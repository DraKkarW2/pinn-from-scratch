# Physics-Informed Neural Networks (PINNs)

> Entraîner un réseau de neurones à résoudre une équation différentielle — sans aucune donnée supervisée.

---

## Contexte

Les modèles d'IA classiques apprennent à partir de données. Mais que se passe-t-il lorsqu'on leur impose, en plus, de respecter des lois physiques ?

Ce projet explore les **Physics-Informed Neural Networks (PINNs)** : une approche où la fonction de perte intègre directement le résidu d'une équation différentielle. Le réseau n'apprend pas à imiter des exemples — il apprend à satisfaire une contrainte mathématique.

Ce notebook s'inscrit dans la continuité de mon projet de [régression symbolique génétique](https://github.com/DraKkarW2/genetic-symbolic-regression) :
- la régression symbolique **découvre** une loi à partir de données
- le PINN **résout** une loi déjà connue, sans données

Deux paradigmes complémentaires vers des modèles capables de représenter le monde physique de manière structurée et interprétable.

---

## Problème résolu

L'équation différentielle ordinaire (ODE) choisie :

$$u'(x) + u(x) = 0, \quad u(0) = 1$$

Sa solution analytique exacte : $u(x) = e^{-x}$

L'objectif est que le réseau retrouve cette solution **uniquement à partir de la contrainte physique**, sans jamais lui montrer la courbe cible.

---

## Approche

| Étape | Description |
|---|---|
| Points de collocation | 100 points dans $[0, 1]$, sans valeurs cibles |
| Architecture | MLP 3 couches — `Linear(1→32) → Tanh → Linear(32→32) → Tanh → Linear(32→1)` |
| Dérivées | Calculées via `torch.autograd.grad` (différentiation automatique) |
| Fonction de perte | $\mathcal{L} = \underbrace{\text{mean}(u'(x) + u(x))^2}_{\text{résidu physique}} + \underbrace{(u(0) - 1)^2}_{\text{condition initiale}}$ |
| Optimiseur | Adam, lr = 1e-3, 3000 epochs |

---

## Résultats

La courbe prédite par le PINN est quasiment confondue avec la solution analytique :

$$\text{MSE} \approx 5{,}2 \times 10^{-8}$$

Le modèle converge de manière stable, sans instabilité numérique, et respecte simultanément l'équation différentielle et la condition initiale.

---

## Ce que ce projet démontre

- Un réseau de neurones peut résoudre une ODE **sans données supervisées**
- La différentiation automatique (autograd) permet d'intégrer directement une contrainte physique dans le gradient
- La fonction de perte PINN est une alternative structurée à la MSE classique
- L'approche est extensible à des EDP plus complexes (chaleur, ondes, Navier-Stokes)

---

## Technologies

- Python, PyTorch
- `torch.autograd` pour la différentiation automatique
- NumPy, Matplotlib
- `torchview` pour la visualisation de l'architecture

---

## Lien avec mes autres projets

Ce projet fait partie d'une réflexion plus large sur les modèles capables de **comprendre** le monde physique, pas seulement de l'approximer :

→ [Régression symbolique génétique](https://github.com/DraKkarW2/genetic-symbolic-regression) — découverte automatique de formules mathématiques par algorithme génétique

---

## Auteur

Projet personnel d'exploration en IA scientifique et apprentissage contraint par la physique.

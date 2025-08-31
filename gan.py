import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential, Model
from keras.layers import Dense, Input, LeakyReLU
from keras.optimizers import Adam
import matplotlib.pyplot as plt

# Load and preprocess data
data = pd.read_csv('C:\\Users\\admin\\Desktop\\bio-end-sem\\archive\\metadata.csv')

lab = LabelEncoder()
for i in data.columns.values:
    data[i] = lab.fit_transform(data[i])

for i in data.columns.values:
    if data[i].skew() > 0:
        data[i] = data[i].fillna(data[i].mean())
    elif data[i].skew() < 0:
        data[i] = data[i].fillna(data[i].median())

# Define features and target
X = data[['Tetracycline', 'Penicillin', 'azm_mic', 'tet_sr', 'log2_tet_mic', 'log2_pen_mic',
          'tet_mic', 'pen_mic', 'Beta.lactamase', 'Azithromycin', 'cip_mic',
          'log2_azm_mic', 'log2_cip_mic', 'cip_sr', 'Ciprofloxacin']].values
Y = pd.get_dummies(data['pen_sr']).values

# Define GAN components
def build_generator(latent_dim, n_features):
    model = Sequential()
    model.add(Dense(128, input_dim=latent_dim))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dense(n_features, activation='tanh'))
    return model

def build_discriminator(n_features):
    model = Sequential()
    model.add(Dense(128, input_dim=n_features))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dense(1, activation='sigmoid'))
    return model

def build_gan(generator, discriminator):
    discriminator.trainable = False
    gan_input = Input(shape=(latent_dim,))
    generated_data = generator(gan_input)
    gan_output = discriminator(generated_data)
    gan = Model(gan_input, gan_output)
    return gan

# GAN Parameters
latent_dim = 100
n_features = X.shape[1]

# Build and compile discriminator
discriminator = build_discriminator(n_features)
discriminator.compile(optimizer=Adam(0.0002, 0.5), loss='binary_crossentropy', metrics=['accuracy'])

# Build generator
generator = build_generator(latent_dim, n_features)

# Build and compile GAN
gan = build_gan(generator, discriminator)
gan.compile(optimizer=Adam(0.0002, 0.5), loss='binary_crossentropy')

# Training GAN
epochs = 10000
batch_size = 32
half_batch = batch_size // 2

for epoch in range(epochs):
    # Train Discriminator
    idx = np.random.randint(0, X.shape[0], half_batch)
    real_data = X[idx]
    
    noise = np.random.normal(0, 1, (half_batch, latent_dim))
    generated_data = generator.predict(noise)
    
    d_loss_real = discriminator.train_on_batch(real_data, np.ones((half_batch, 1)))
    d_loss_fake = discriminator.train_on_batch(generated_data, np.zeros((half_batch, 1)))
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
    
    # Train Generator
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    valid_y = np.ones((batch_size, 1))
    g_loss = gan.train_on_batch(noise, valid_y)
    
    if epoch % 1000 == 0 or epoch == epochs - 1:
        print(f"{epoch} [D loss: {d_loss[0]}, acc.: {100 * d_loss[1]}] [G loss: {g_loss}]")

# Generating new data
noise = np.random.normal(0, 1, (10, latent_dim))
gen_data = generator.predict(noise)
print("Generated Data Samples:")
print(gen_data)

# Visualizing generated data
plt.figure(figsize=(10, 5))
plt.plot(gen_data)
plt.title('Generated Data Samples')
plt.show()

/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */


// Ignore Spelling: FFN Nums

using MatrixFFN.Tools;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using DbaseFrame;

namespace MatrixFFN
{
    /// <summary>
    /// <para>ILGPU-variant of the class 'FFN'</para>
    /// FFN = feed-forward-network. A classic sigmoid network with
    /// automatic data normalization.
    /// <para>
    /// I though I will do it all with 'decimal' - bad try. It's still a
    /// construction site and thus i will make it the dirty way
    /// with double.
    /// </para>
    /// </summary>
    public class FFN_ILGPU : IDisposable
    {
        /// <summary>
        /// created on: 12.09.2024
        /// last edit: 26.12.26
        /// </summary>
        public Version version = new("1.8.0");
        /// <summary>
        /// 'Train_LocalData' lets 'netLayers[ 0 ]' point to a matrix of 'localNetLayers0'
        /// ( no clone for the speed ), then it must not be freed with the network layers.
        /// </summary>
        bool netLayers0IsLocal = false;
        /// <summary>
        /// ILGPU: the device of this network ( 17.12.26 ), all its matrices are on it
        /// </summary>
        ILGPU.Runtime.Accelerator accelerator;
        /// <summary>
        /// name and type of the device of this network
        /// </summary>
        public string deviceName
        {
            get { return ( $"{accelerator.Device.Name} ( {accelerator.AcceleratorType} )" ); }

        }   // end: deviceName
        /// <summary>
        /// number of the layers.
        /// </summary>
        int layersNo;
        /// <summary>
        /// weight matrices
        /// </summary>
        MatrixILGPU[] weights;
        /// <summary>
        /// weight matrices transposed
        /// </summary>
        MatrixILGPU[] weightsT;
        /// <summary>
        /// special matrix for the learn rates to deliver the alphas
        /// </summary>
        MatrixILGPU[] weightsLearnrates;
        /// <summary>
        /// for the error correction: delta weight matrices
        /// </summary>
        MatrixILGPU[] deltaWeights;
        /// <summary>
        /// for the error correction: delta weight matrices transposed
        /// </summary>
        MatrixILGPU[] deltaWeightsT;
        /// <summary>
        /// error value in the error correction transposed
        /// </summary>
        MatrixILGPU[] layersErrorT;
        /// <summary>
        /// derived activation transposed
        /// </summary>
        MatrixILGPU[] gradientT;
        /// <summary>
        /// bias matrix transposed
        /// </summary>
        MatrixILGPU[] biasT;
        /// <summary>
        /// target pattern for the error reflection ( transposed )
        /// </summary>
        MatrixILGPU targetT;
        /// <summary>
        /// network matrices of the layers used for learning
        /// </summary>
        MatrixILGPU[] netLayers;
        /// <summary>
        /// network matrices of the layers used for learning ( transposed )
        /// </summary>
        MatrixILGPU[] netLayersT;
        /// <summary>
        /// Matrix for the learning rates. Normalization influences
        /// them and this can happen soft in the hidden layers ( transposed ).
        /// </summary>
        MatrixILGPU[] learnRateT;
        /// <summary>
        /// Additional matrix for the faster learning. Is giving the
        /// learn rate of the previous layer ( transposed ).
        /// </summary>
        MatrixILGPU[] learnRateTprev;
        /// <summary>
        /// Normalization with the 'DataNetILGPU' ?
        /// </summary>
        bool normalizeData;
        /// <summary>
        /// Parameter from the constructor.
        /// <para>
        /// Ex.: 3 layers { 2, 4, 3 }  or 4 layers { 3, 4, 5, 2 }
        /// </para>
        /// <para>
        /// Important: first value is input layer,
        /// last value is output layer
        /// </para>
        /// </summary>
        public int[] layersTopic;
        /// <summary>
        /// You gain it from 'Fit' and is the sum about all epochs.
        /// </summary>
        public double errorSum;
        /// <summary>
        /// Here the error sum is parted through all epochs.
        /// </summary>
        public double errorMedian;
        /// <summary>
        /// This 'DataNetILGPU' normalizes the input data and delivers
        /// feature specific learning rates.
        /// </summary>
        DataNetILGPU dNetInput;
        /// <summary>
        /// This 'DataNetILGPU' normalizes the output data and delivers
        /// feature specific learning rates.
        /// </summary>
        DataNetILGPU dNetOutput;
        /// <summary>
        /// Filename for the file functions.
        /// </summary>
        public string fileName;
        /// <summary>
        /// Counter for the learn epochs.
        /// </summary>
        public long epochsNumber;
        /// <summary>
        /// 'Time-string' from 'stopWatchPredict'.
        /// </summary>
        public string timePredict;
        /// <summary>
        /// Time stopper for 'Predict'
        /// </summary>
        public StopWatch stopWatchPredict;
        /// <summary>
        /// 'Time-string' from 'stopWatchTrain'.
        /// </summary>
        public string timeTrain;
        /// <summary>
        /// Time stopper for 'Train'
        /// </summary>
        public StopWatch stopWatchTrain;
        /// <summary>
        /// 'Time-string' from 'stopWatchFit'.
        /// </summary>
        public string timeFit = "";
        /// <summary>
        /// Time stopper for 'Fit'
        /// </summary>
        public StopWatch stopWatchFit;
        /// <summary>
        /// Error list out of the lifetime of training
        /// ( twin to 'listErrorEpochs' ).
        /// </summary>
        public List<double> listErrorAmount;
        /// <summary>
        /// Epochs list out of the lifetime of training 
        /// ( twin to 'listErrorAmount' ).
        /// </summary>
        public List<long> listEpochs;
        /// <summary>
        /// Font end is 'CanvasTopic' using this string.
        /// </summary>
        public string workingTopic = "";
        /// <summary>
        /// A bool for the 'SetLearningRate'.
        /// </summary>
        bool adaptLernRate = false;
        /// <summary>
        /// Saved scaling factor of the learn rates.
        /// </summary>
        double adaptLernRateOld = 1;
        /// <summary>
        /// can be loaded with 'LoadDataFromExcel()'
        /// </summary>
        public double[][] localInputArrayField;
        /// <summary>
        /// can be loaded with 'LoadDataFromExcel()'
        /// </summary>
        public double[][] localOutputArrayField;
        /// <summary>
        /// normed version of
        /// </summary>
        double[][] localInputArrayFieldNormed;
        /// <summary>
        /// normed version of
        /// </summary>
        double[][] localOutputArrayFieldNormed;
        /// <summary>
        /// input data field for the speed
        /// </summary>
        MatrixILGPU[] localNetLayers0;
        /// <summary>
        /// output data field for the speed
        /// </summary>
        MatrixILGPU[] localtargetT;
        /// <summary>
        /// Excel Interop for the data import.
        /// </summary>
        public ExcelInterop myData = null!;
        /// <summary>
        /// local data dimension input
        /// </summary>
        public int localIns = 0;
        /// <summary>
        /// local data dimension output
        /// </summary>
        public int localOuts = 0;
        /// <summary>
        /// result text from the Fit-function
        /// </summary>
        public string fitText = "";
        /// <summary>
        /// temperature T of the sigmoid: 1 / ( 1 + e^( -x / T ) ), the derivative s * ( 1 - s ) / T.
        /// <para>Default 1 ( the classic sigmoid ). It is saved with the net; old files load with 1.</para>
        /// <para>Changing it on a trained net changes its answers ( like dividing all weights and biases by T ).</para>
        /// <para>Measured best region 0.4 - 0.6, see the README, chapter about the temperature ( 26.12.26 ).</para>
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">T not greater than 0 or not finite</exception>
        public double temperature
        {
            get { return ( _temperature ); }
            set
            {
                if ( !( value > 0 ) || double.IsInfinity( value ) )
                    throw new ArgumentOutOfRangeException( nameof( temperature ), value,
                        "FFN_ILGPU.temperature: the temperature must be greater than 0 and finite, Abort!" );
                _temperature = value;

            }

        }   // end: temperature
        /// <summary>
        /// value behind 'temperature'
        /// </summary>
        double _temperature = 1.0;

        /// <summary>
        /// The constructor is the only way to init a new network. Including
        /// every shape of every matrix used. No shape changing at a different
        /// spot is possible.
        /// <para>
        /// There must be always one hidden layer minimum with this network.
        /// </para>
        /// </summary>
        /// <param name="layersIn">Ex.: layers = { 2, 3, 1 } or = { 3, 15, 7, 2 }</param>
        /// <param name="normalize">New: data normalization by 'DataNetILGPU'ing.</param>
        /// <param name="name">filename for the net</param>
        /// <param name="device">the device ( 17.12.26 ), null: 'MatrixILGPU.deviceChoice'</param>
        /// <param name="temperature">temperature T of the sigmoid, greater than 0 ( default 1 )</param>
        public FFN_ILGPU( int[] layersIn, bool normalize, string name = "FFN_ILGPU.netz", DeviceChoice_ILGPU? device = null, double temperature = 1.0 )
        {
            this.temperature = temperature;
            // ILGPU: the device of the network, before the first matrix
            accelerator = ( device == null ) ? MatrixILGPU.DefaultAccelerator( ) : MatrixILGPU.GetAccelerator( device.Value );
            // simple initiation
            layersTopic = (int[])layersIn;
            layersNo = layersTopic.Length;
            fileName = (string)name;
            targetT = new MatrixILGPU( accelerator, 1, layersTopic[ layersNo - 1 ], 0 );
            normalizeData = normalize;
            dNetInput = new DataNetILGPU();
            dNetOutput = new DataNetILGPU( "out" );
            epochsNumber = 0;
            errorSum = 0;
            errorMedian = 0;
            timePredict = "";
            timeTrain = "";
            stopWatchPredict = new StopWatch();
            stopWatchTrain = new StopWatch();
            stopWatchFit = new StopWatch();
            localInputArrayField = new double[ 1 ][];
            localOutputArrayField = new double[ 1 ][];
            localInputArrayFieldNormed = new double[ 1 ][];
            localOutputArrayFieldNormed = new double[ 1 ][];
            localNetLayers0 = new MatrixILGPU[ 1 ];
            localtargetT = new MatrixILGPU[ 1 ];

            ParseTopic();

            // init the in-between layers ( 1 less than layers )
            weights = new MatrixILGPU[ layersNo - 1 ];
            weightsT = new MatrixILGPU[ layersNo - 1 ];
            weightsLearnrates = new MatrixILGPU[ layersNo - 1 ];
            deltaWeights = new MatrixILGPU[ layersNo - 1 ];
            deltaWeightsT = new MatrixILGPU[ layersNo - 1 ];
            for ( int pos = 0; pos < ( layersNo - 1 ); pos++ )
            {   // Info: the 'vectors' are transposed
                weights[ pos ] = new MatrixILGPU( accelerator,
                    layersTopic[ pos ], layersTopic[ pos + 1 ], -1, 1 );
                weightsT[ pos ] = MatrixILGPU.Transpose( weights[ pos ] );
                weightsLearnrates[ pos ] = new MatrixILGPU( accelerator,
                    layersTopic[ pos ], layersTopic[ pos + 1 ], 1 );
                deltaWeights[ pos ] = new MatrixILGPU( accelerator,
                    layersTopic[ pos ], layersTopic[ pos + 1 ], 0 );
                deltaWeightsT[ pos ] = MatrixILGPU.Transpose( deltaWeights[ pos ] );

            }

            // init the layers
            biasT = new MatrixILGPU[ layersNo ];
            learnRateT = new MatrixILGPU[ layersNo ];
            learnRateTprev = new MatrixILGPU[ layersNo ];
            netLayers = new MatrixILGPU[ layersNo ];
            netLayersT = new MatrixILGPU[ layersNo ];
            layersErrorT = new MatrixILGPU[ layersNo ];
            gradientT = new MatrixILGPU[ layersNo ];
            for ( int pos = 0; pos < layersNo; pos++ )
            {
                biasT[ pos ] = new MatrixILGPU( accelerator,
                    1, layersTopic[ pos ], -1, 1 );
                learnRateT[ pos ] = new MatrixILGPU( accelerator, 1, layersTopic[ pos ], 0.1 );
                learnRateTprev[ pos ] = new MatrixILGPU( accelerator, 1, layersTopic[ pos ], 0.1 );
                netLayers[ pos ] = new MatrixILGPU( accelerator, layersTopic[ pos ], 1, 0.0 );
                netLayersT[ pos ] = MatrixILGPU.Transpose( netLayers[ pos ] );
                //gradientT[pos] = new MatrixILGPU(1, layersTopic[pos], 0);
                gradientT[ pos ] = MatrixILGPU.Transpose( netLayers[ pos ] );
                layersErrorT[ pos ] = new MatrixILGPU( accelerator, 1, layersTopic[ pos ], 0 );

            }
            // lists for errors and epochs
            listEpochs = new List<long>();
            listErrorAmount = new List<double>();

        }   // end: FFN_ILGPU ( constructor )

        /// <summary>
        /// This constructor loads an already saved network.
        /// </summary>
        /// <param name="name">the files name</param>
        /// <param name="device">the device ( 17.12.26 ), null: 'MatrixILGPU.deviceChoice'</param>
        public FFN_ILGPU( string name, DeviceChoice_ILGPU? device = null )
        {
            // ILGPU: the device of the network, before the first matrix
            accelerator = ( device == null ) ? MatrixILGPU.DefaultAccelerator( ) : MatrixILGPU.GetAccelerator( device.Value );
            // simple initiation
            layersTopic = new int[ 1 ];
            layersNo = layersTopic.Length;
            fileName = (string)name;
            targetT = new MatrixILGPU( accelerator, 1, layersTopic[ layersNo - 1 ], 0 );
            normalizeData = true;
            dNetInput = new DataNetILGPU();
            dNetOutput = new DataNetILGPU( "out" );
            epochsNumber = 0;
            errorSum = 0;
            errorMedian = 0;
            timePredict = "";
            timeTrain = "";
            stopWatchPredict = new StopWatch();
            stopWatchTrain = new StopWatch();
            stopWatchFit = new StopWatch();
            localInputArrayField = new double[ 1 ][];
            localOutputArrayField = new double[ 1 ][];
            localInputArrayFieldNormed = new double[ 1 ][];
            localOutputArrayFieldNormed = new double[ 1 ][];
            localNetLayers0 = new MatrixILGPU[ 1 ];
            localtargetT = new MatrixILGPU[ 1 ];

            ParseTopic();

            // init the in-between layers ( 1 less than layers )
            weights = new MatrixILGPU[ layersNo - 1 ];
            weightsT = new MatrixILGPU[ layersNo - 1 ];
            weightsLearnrates = new MatrixILGPU[ layersNo - 1 ];
            deltaWeights = new MatrixILGPU[ layersNo - 1 ];
            deltaWeightsT = new MatrixILGPU[ layersNo - 1 ];

            // init the layers
            biasT = new MatrixILGPU[ layersNo ];
            learnRateT = new MatrixILGPU[ layersNo ];
            learnRateTprev = new MatrixILGPU[ layersNo ];
            netLayers = new MatrixILGPU[ layersNo ];
            netLayersT = new MatrixILGPU[ layersNo ];
            layersErrorT = new MatrixILGPU[ layersNo ];
            gradientT = new MatrixILGPU[ layersNo ];

            // lists for errors and epochs
            listEpochs = new List<long>();
            listErrorAmount = new List<double>();

            fileName = (string)name;
            LoadData( fileName );

        }   // end: FFN_ILGPU ( constructor )

        // -------------------------------------        output functions

        /// <summary>
        /// standard output of the 'Matrix'.
        /// </summary>
        /// <returns>string representation of the 'Matrix'</returns>
        override
        public string ToString( )
        {
            string meldung = "--------------------------------------------------\n";
            meldung += "Network has the topic of "
                + ArrayToString( layersTopic ) + "\n";
            meldung += "--------------------------------------------------\n";
            return ( meldung );

        }   // end: ToString

        /// <summary>
        /// Gives the 'Matrix' via ToString() to standard output.
        /// </summary>
        public void Print( )
        {
            System.Console.WriteLine( ToString() );

        }   // end: Print

        /// <summary>
        /// Helper function for writing arrays into a string.
        /// </summary>
        /// <param name="data"></param>
        /// <returns>the data as 'string'</returns>
        public string ArrayToString( int[] data )
        {
            string text = "";

            text += $" [ {string.Join( ", ", data )} ] ";
            text += "\n";

            return ( text );

        }   // end: ArrayToString

        // -----------------------------------------      SaveData

        /// <summary>
        /// Saves the network ( every variable ). 
        /// <para>Info: you need to train minimum once to have something to save!</para>
        /// </summary>
        /// <param name="name">chosen filename</param>
        public void SaveData( string name )
        {
            fileName = name;
            if ( epochsNumber == 0 )
                return;
            string tempName = fileName + ".tmp";   // the old file stays until the new one is complete
            using var writer = new BinaryWriter( File.Create( tempName ) );
            writer.Write( biasT.Length );
            for ( int pos = 0; pos < biasT.Length; pos++ )
                biasT[ pos ].SaveDataToWriter( writer );
            writer.Write( fileName );
            writer.Write( deltaWeights.Length );
            for ( int pos = 0; pos < deltaWeights.Length; pos++ )
                deltaWeights[ pos ].SaveDataToWriter( writer );
            writer.Write( deltaWeightsT.Length );
            for ( int pos = 0; pos < deltaWeightsT.Length; pos++ )
                deltaWeightsT[ pos ].SaveDataToWriter( writer );
            dNetOutput.SaveDataToWriter( writer );
            dNetInput.SaveDataToWriter( writer );
            writer.Write( epochsNumber );
            writer.Write( errorMedian );
            writer.Write( errorSum );
            writer.Write( weights.Length );
            for ( int pos = 0; pos < weights.Length; pos++ )
                weights[ pos ].SaveDataToWriter( writer );
            writer.Write( weightsT.Length );
            for ( int pos = 0; pos < weightsT.Length; pos++ )
                weightsT[ pos ].SaveDataToWriter( writer );
            writer.Write( gradientT.Length );
            for ( int pos = 0; pos < gradientT.Length; pos++ )
                gradientT[ pos ].SaveDataToWriter( writer );
            writer.Write( learnRateT.Length );
            for ( int pos = 0; pos < learnRateT.Length; pos++ )
                learnRateT[ pos ].SaveDataToWriter( writer );
            writer.Write( netLayers.Length );
            for ( int pos = 0; pos < netLayers.Length; pos++ )
                netLayers[ pos ].SaveDataToWriter( writer );
            writer.Write( netLayersT.Length );
            for ( int pos = 0; pos < netLayersT.Length; pos++ )
                netLayersT[ pos ].SaveDataToWriter( writer );
            writer.Write( normalizeData );
            writer.Write( layersNo );
            writer.Write( layersTopic.Length );
            for ( int pos = 0; pos < layersTopic.Length; pos++ )
                writer.Write( layersTopic[ pos ] );
            writer.Write( layersErrorT.Length );
            for ( int pos = 0; pos < layersErrorT.Length; pos++ )
                layersErrorT[ pos ].SaveDataToWriter( writer );
            targetT.SaveDataToWriter( writer );
            writer.Write( timePredict );
            writer.Write( timeTrain );
            writer.Write( timeFit );
            writer.Write( workingTopic );
            // the two lists
            writer.Write( listEpochs.Count );
            for ( int pos = 0; pos < listEpochs.Count; pos++ )
                writer.Write( listEpochs[ pos ] );
            writer.Write( listErrorAmount.Count );
            for ( int pos = 0; pos < listErrorAmount.Count; pos++ )
                writer.Write( listErrorAmount[ pos ] );
            writer.Write( adaptLernRate );
            writer.Write( adaptLernRateOld );
            writer.Write( fitText );
            writer.Write( weightsLearnrates.Length );
            for ( int pos = 0; pos < weightsLearnrates.Length; pos++ )
                weightsLearnrates[ pos ].SaveDataToWriter( writer );
            writer.Write( learnRateTprev.Length );
            for ( int pos = 0; pos < learnRateTprev.Length; pos++ )
                learnRateTprev[ pos ].SaveDataToWriter( writer );
            writer.Write( temperature );        // since 1.8.0 ( 26.12.26 ), older files end before
            writer.Close( );
            File.Move( tempName, fileName, true );

        }   // end: SaveData

        // ------------------------------------      LoadData

        /// <summary>
        /// Loads a saved network. You can use it from the constructor or in between
        /// loosing your old network. A complete init will happen to all data fields.
        /// </summary>
        /// <param name="name">filename</param>
        public void LoadData( string name )
        {
            // a broken or old file throws here, before the network is changed
            // ( the constructor 'FFN_ILGPU( string )' has 'layersNo' 1 and reads only once )
            if ( layersNo > 1 )
                new FFN_ILGPU( name ).Dispose( );
            if ( !name.Equals( fileName ) )
                fileName = name;
            // the old network matrices are replaced, so their GPU memory is freed
            FreeNetMatrices( );

            using var reader = new BinaryReader( File.OpenRead( fileName ) );
            int tempInt;
            tempInt = reader.ReadInt32( );
            biasT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < biasT.Length; pos++ )
                biasT[ pos ] = new MatrixILGPU( accelerator, reader );
            fileName = reader.ReadString( );
            tempInt = reader.ReadInt32( );
            deltaWeights = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < deltaWeights.Length; pos++ )
                deltaWeights[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            deltaWeightsT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < deltaWeightsT.Length; pos++ )
                deltaWeightsT[ pos ] = new MatrixILGPU( accelerator, reader );
            dNetOutput = new DataNetILGPU( reader );
            dNetInput = new DataNetILGPU( reader );
            epochsNumber = reader.ReadInt64( );
            errorMedian = reader.ReadDouble( );
            errorSum = reader.ReadDouble( );
            tempInt = reader.ReadInt32( );
            weights = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < weights.Length; pos++ )
                weights[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            weightsT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < weightsT.Length; pos++ )
                weightsT[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            gradientT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < gradientT.Length; pos++ )
                gradientT[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            learnRateT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < tempInt; pos++ )
                learnRateT[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            netLayers = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < netLayers.Length; pos++ )
                netLayers[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            netLayersT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < netLayersT.Length; pos++ )
                netLayersT[ pos ] = new MatrixILGPU( accelerator, reader );
            normalizeData = reader.ReadBoolean( );
            layersNo = reader.ReadInt32( );
            tempInt = reader.ReadInt32( );
            layersTopic = new int[ tempInt ];
            for ( int pos = 0; pos < layersTopic.Length; pos++ )
                layersTopic[ pos ] = reader.ReadInt32( );
            tempInt = reader.ReadInt32( );
            layersErrorT = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < layersErrorT.Length; pos++ )
                layersErrorT[ pos ] = new MatrixILGPU( accelerator, reader );
            targetT = new MatrixILGPU( accelerator, reader );
            timePredict = reader.ReadString( );
            timeTrain = reader.ReadString( );
            timeFit = reader.ReadString( );
            workingTopic = reader.ReadString( );
            // the two lists
            tempInt = reader.ReadInt32( );
            listEpochs = new List<long>( );
            if ( tempInt > 0 )
                for ( int pos = 0; pos < tempInt; pos++ )
                    listEpochs.Add( reader.ReadInt64( ) );
            tempInt = reader.ReadInt32( );
            listErrorAmount = new List<double>( );
            if ( tempInt > 0 )
                for ( int pos = 0; pos < tempInt; pos++ )
                    listErrorAmount.Add( reader.ReadDouble( ) );

            stopWatchPredict = new StopWatch( );
            stopWatchTrain = new StopWatch( );
            stopWatchFit = new StopWatch( );
            adaptLernRate = reader.ReadBoolean( );
            adaptLernRateOld = reader.ReadDouble( );
            fitText = reader.ReadString( );
            tempInt = reader.ReadInt32( );
            weightsLearnrates = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < weightsLearnrates.Length; pos++ )
                weightsLearnrates[ pos ] = new MatrixILGPU( accelerator, reader );
            tempInt = reader.ReadInt32( );
            learnRateTprev = new MatrixILGPU[ tempInt ];
            for ( int pos = 0; pos < learnRateTprev.Length; pos++ )
                learnRateTprev[ pos ] = new MatrixILGPU( accelerator, reader );
            // since 1.8.0 ( 26.12.26 ): the temperature; an older file ends here and loads with 1
            if ( reader.BaseStream.Position < reader.BaseStream.Length )
                temperature = reader.ReadDouble( );
            else
                temperature = 1.0;
            // end: using

        }   // end: LoadData

        // ----------------------------       NORMALIZATIONS

        /// <summary>
        /// Delivers via the 'DataNetILGPU' ( input ) the converted values.
        /// </summary>
        /// <param name="realData">field input numbers ( whole layer )</param>
        /// <returns>field of normalized values</returns>
        public double[] NormInputArray( double[] realData )
        {
            if ( realData.Length != layersTopic[ 0 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.NormInputArray: data has to fit to the network layer, Abort!",
                        "( realData.Length != layersTopic[ 0 ] )" );
            // the normalization is set by the first 'Fit' ( or loaded with the net )
            if ( dNetInput.data.Count != layersTopic[ 0 ] )
                throw new InvalidOperationException(
                    "FFN_ILGPU.NormInputArray: the normalization is not set yet, call 'Fit' first, Abort!" );

            double[] doubles = new double[realData.Length];
            for ( int pos = 0; pos < realData.Length; pos++ )
            {
                Pattern pattern = (Pattern)dNetInput.data[pos];
                doubles[ pos ] =
                    pattern.GetNormedValue( realData[ pos ] );

            }
            return ( doubles );

        }   // end: NormInputArray

        /// <summary>
        /// Delivers via the 'DataNet' ( output ) the converted values.
        /// </summary>
        /// <param name="realData">field output numbers ( whole layer )</param>
        /// <returns>field of normalized values</returns>
        public double[] NormOutputArray( double[] realData )
        {
            if ( realData.Length != layersTopic[ layersNo - 1 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.NormOutputArray: data has to fit to the network layer, Abort!",
                        "( realData.Length != layersTopic[ layersNo - 1 ] )" );
            // the normalization is set by the first 'Fit' ( or loaded with the net )
            if ( dNetOutput.data.Count != layersTopic[ layersNo - 1 ] )
                throw new InvalidOperationException(
                    "FFN_ILGPU.NormOutputArray: the normalization is not set yet, call 'Fit' first, Abort!" );

            double[] doubles = new double[realData.Length];
            for ( int pos = 0; pos < realData.Length; pos++ )
            {
                Pattern pattern = (Pattern)dNetOutput.data[pos];
                doubles[ pos ] =
                    pattern.GetNormedValue( realData[ pos ] );

            }
            return ( doubles );

        }   // end: NormOutputArray

        /// <summary>
        /// Delivers via the 'DataNetILGPU' ( input ) the converted numbers.
        /// </summary>
        /// <param name="normedData">field of numbers ( whole layer )</param>
        /// <returns>field with denormalized values</returns>
        public double[] DeNormInputArray( double[] normedData )
        {
            if ( normedData.Length != layersTopic[ 0 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.DeNormInputArray: data has to fit to the network layer, Abort!",
                        "( normedData.Length != layersTopic[ 0 ] )" );
            // the normalization is set by the first 'Fit' ( or loaded with the net )
            if ( dNetInput.data.Count != layersTopic[ 0 ] )
                throw new InvalidOperationException(
                    "FFN_ILGPU.DeNormInputArray: the normalization is not set yet, call 'Fit' first, Abort!" );

            double[] doubles = new double[normedData.Length];
            for ( int pos = 0; pos < normedData.Length; pos++ )
            {
                Pattern pattern = (Pattern)dNetInput.data[pos];
                doubles[ pos ] =
                    pattern.GetRealValue( normedData[ pos ] );

            }
            return ( doubles );

        }   // end: DeNormInputArray

        /// <summary>
        /// Delivers via the 'DataNet' ( output ) the converted numbers.
        /// </summary>
        /// <param name="normedData">field of numbers ( whole layer )</param>
        /// <returns>field with denormalised values</returns>
        public double[] DeNormOutputArray( double[] normedData )
        {
            if ( normedData.Length != layersTopic[ layersNo - 1 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.DeNormOutputArray: data has to fit to the network layer, Abort!",
                        "( normedData.Length != layersTopic[ layersNo - 1 ] )" );
            // the normalization is set by the first 'Fit' ( or loaded with the net )
            if ( dNetOutput.data.Count != layersTopic[ layersNo - 1 ] )
                throw new InvalidOperationException(
                    "FFN_ILGPU.DeNormOutputArray: the normalization is not set yet, call 'Fit' first, Abort!" );

            double[] doubles = new double[normedData.Length];
            for ( int pos = 0; pos < normedData.Length; pos++ )
            {
                Pattern pattern = (Pattern)dNetOutput.data[pos];
                doubles[ pos ] =
                    pattern.GetRealValue( normedData[ pos ] );

            }
            return ( doubles );

        }   // end: DeNormOutputArray

        // -------------------------------       Predict

        /// <summary>
        /// This function makes a 'feed forward predict' 
        /// on the given data.
        /// <para>Normalized stays normalized. 
        /// The flag 'normalizeData' will take care of that.</para>
        /// </summary>
        /// <param name="inputLayer">input data into the net</param>
        /// <returns>predicted output values</returns>
        public double[] Predict( double[] inputLayer )
        {
            if ( inputLayer.Length != layersTopic[ 0 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.Predict: data has to fit to the network layer, Abort!",
                        "( inputLayer.Length != layersTopic[ 0 ] )" );

            stopWatchPredict.Start();
            double[] inputData = (double[])inputLayer;
            if ( normalizeData )
                inputData = NormInputArray( inputData );
            MatrixILGPU[] layersT = new MatrixILGPU[layersNo];
            layersT[ 0 ] =
                MatrixILGPU.FromArrayTranspose( inputData, accelerator );
            // info: the layers are not initialized on a 'Predict'
            for ( int pos = 0; pos < ( layersT.Length - 1 ); pos++ )
            {
                layersT[ pos + 1 ] =
                    MatrixILGPU.Multiply( weights[ pos ], layersT[ pos ] );
                layersT[ pos + 1 ].AddMatrix( biasT[ pos + 1 ] );
                layersT[ pos + 1 ].ToSigmoid( temperature );

            }
            double[] outputLayer = layersT[layersT.Length - 1].ToArray();
            foreach ( MatrixILGPU layer in layersT )
                layer.Dispose( );
            if ( normalizeData )
                outputLayer = DeNormOutputArray( outputLayer );
            stopWatchPredict.Stop();
            timePredict = stopWatchPredict.ToString();

            return ( outputLayer );

        }   // end: Predict

        /// <summary>
        /// This function makes a 'feed forward predict' on many inputs at once: a block of inputs
        /// is pushed through the net as one matrix ( inputs, nodes ).
        /// <para>The result is the same as calling 'Predict' for every input. The inputs are
        /// tiled into windows, so the memory of the device is not the limit.</para>
        /// </summary>
        /// <param name="inputLayers">field of inputs ( one input layer each )</param>
        /// <param name="window">number of inputs in one tile</param>
        /// <returns>field of predicted outputs</returns>
        public double[][] PredictBlock( double[][] inputLayers, int window = 4096 )
        {
            if ( window < 1 )
                throw new ArgumentException(
                    "FFN_ILGPU.PredictBlock: the window has to be at least 1, Abort!", "( window < 1 )" );
            foreach ( double[] inputLayer in inputLayers )
                if ( inputLayer.Length != layersTopic[ 0 ] )
                    throw new ArgumentException(
                        "FFN_ILGPU.PredictBlock: data has to fit to the network layer, Abort!",
                            "( inputLayer.Length != layersTopic[ 0 ] )" );

            stopWatchPredict.Start();
            double[][] outputLayers = new double[ inputLayers.Length ][];
            for ( int start = 0; start < inputLayers.Length; start += window )
            {   // one tile
                int block = Math.Min( window, inputLayers.Length - start );
                MatrixILGPU layer = new( accelerator, block, layersTopic[ 0 ], 0.0 );
                for ( int pos = 0; pos < block; pos++ )
                {
                    double[] inputData = inputLayers[ start + pos ];
                    if ( normalizeData )
                        inputData = NormInputArray( inputData );
                    for ( int node = 0; node < inputData.Length; node++ )
                        layer.data[ pos, node ] = inputData[ node ];

                }
                layer.SynchronizeGPU();
                for ( int pos = 0; pos < ( layersNo - 1 ); pos++ )
                {
                    MatrixILGPU next = new( accelerator, block, layersTopic[ pos + 1 ], 0.0 );
                    MatrixILGPU.Multiply( weights[ pos ], layer, next );
                    // the bias ( 1, nodes ) is repeated for every input of the tile
                    biasT[ pos + 1 ].SynchronizeCPU();
                    using ( MatrixILGPU bias = new( accelerator, block, layersTopic[ pos + 1 ], 0.0 ) )
                    {
                        for ( int row = 0; row < block; row++ )
                            for ( int node = 0; node < layersTopic[ pos + 1 ]; node++ )
                                bias.data[ row, node ] = biasT[ pos + 1 ].data[ 0, node ];
                        bias.SynchronizeGPU();
                        next.AddMatrix( bias );

                    }
                    next.ToSigmoid( temperature );
                    layer.Dispose();
                    layer = next;

                }
                layer.SynchronizeCPU();
                for ( int pos = 0; pos < block; pos++ )
                {
                    double[] outputLayer = new double[ layersTopic[ layersNo - 1 ] ];
                    for ( int node = 0; node < outputLayer.Length; node++ )
                        outputLayer[ node ] = layer.data[ pos, node ];
                    if ( normalizeData )
                        outputLayer = DeNormOutputArray( outputLayer );
                    outputLayers[ start + pos ] = outputLayer;

                }
                layer.Dispose();

            }   // end: one tile
            stopWatchPredict.Stop();
            timePredict = stopWatchPredict.ToString();

            return ( outputLayers );

        }   // end: PredictBlock

        /// <summary>
        /// This function makes a 'feed forward predict'
        /// on the given local data.
        /// <para>Normalized stays normalized.
        /// The flag 'normalizeData' will take care of that.</para>
        /// </summary>
        /// <param name="patternNumber">local input data into the net</param>
        /// <returns>predicted output values</returns>
        public double[] Predict_LocalData( int patternNumber )
        {
            // no data loaded or no such number: say it, instead of a 'NullReferenceException' ( 24.12.26 )
            if ( ( patternNumber < 0 ) || ( patternNumber >= localInputArrayField.Length )
                || ( localInputArrayField[ patternNumber ] == null ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Predict_LocalData: no local data with this number ( 'LoadDataFromExcel' first ), Abort!",
                        "( ( patternNumber < 0 ) || ( patternNumber >= localInputArrayField.Length )" +
                        "\r\n|| ( localInputArrayField[ patternNumber ] == null ) )" );
            if ( localInputArrayField[ patternNumber ].Length != layersTopic[ 0 ] )
                throw new ArgumentException(
                    "FFN_ILGPU.Predict_LocalData: data has to fit to the network layer, Abort!",
                        "( localInputArrayField[ patternNumber ].Length != layersTopic[ 0 ] )" );

            stopWatchPredict.Start();
            double[] inputData = (double[])localInputArrayField[ patternNumber ];
            if ( normalizeData )
                inputData = NormInputArray( inputData );
            MatrixILGPU[] layersT = new MatrixILGPU[layersNo];
            layersT[ 0 ] =
                MatrixILGPU.FromArrayTranspose( inputData, accelerator );
            // info: the layers are not initialized on a 'Predict'
            for ( int pos = 0; pos < ( layersT.Length - 1 ); pos++ )
            {
                layersT[ pos + 1 ] =
                    MatrixILGPU.Multiply( weights[ pos ], layersT[ pos ] );
                layersT[ pos + 1 ].AddMatrix( biasT[ pos + 1 ] );
                layersT[ pos + 1 ].ToSigmoid( temperature );

            }
            double[] outputLayer = layersT[layersT.Length - 1].ToArray();
            foreach ( MatrixILGPU layer in layersT )
                layer.Dispose( );
            if ( normalizeData )
                outputLayer = DeNormOutputArray( outputLayer );
            stopWatchPredict.Stop();
            timePredict = stopWatchPredict.ToString();

            return ( outputLayer );

        }   // end: Predict_LocalData

        // -----------------------------------     Train

        /// <summary>
        /// Trains the network with the given input/output pattern.
        /// <para>The 'mean square sum'-error is used.</para>
        /// </summary>
        /// <param name="inputLayer">input layer</param>
        /// <param name="outputLayer">output layer</param>
        /// <returns>delivers the error value</returns>
        public double Train( double[] inputLayer, double[] outputLayer )
        {
            if ( ( inputLayer.Length != layersTopic[ 0 ] )
                || ( outputLayer.Length != layersTopic[ layersNo - 1 ] ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Train: data has to fit to the network layers, Abort!",
                        "( ( inputLayer.Length != layersTopic[ 0 ] )" +
                        "\r\n|| ( outputLayer.Length != layersTopic[ layersNo -1 ] ) )" );

            stopWatchTrain.Start();
            biasOnCpu = false;      // 'Train' changes the GPU-side of the bias ( 19.12.26 )
            double[] inputData = (double[])inputLayer;
            double[] outputData = (double[])outputLayer;
            if ( normalizeData )
            {
                inputData = NormInputArray( inputData );
                outputData = NormOutputArray( outputData );
            }
            // forward the data into the input layer
            if ( !netLayers0IsLocal )
                netLayers[ 0 ].Dispose( );
            netLayers[ 0 ] = MatrixILGPU.FromArray( inputData, accelerator );
            netLayers0IsLocal = false;
            MatrixILGPU.Transpose( netLayers[ 0 ], netLayersT[ 0 ] );
            // now the forward step as loop over the layers starts
            for ( int pos = 0; pos < ( layersNo - 1 ); pos++ )
            {   // from here we can target for the speed
                MatrixILGPU.Multiply( weights[ pos ], netLayersT[ pos ],
                    netLayersT[ pos + 1 ] );
                netLayersT[ pos + 1 ].AddMatrix( biasT[ pos + 1 ] );
                netLayersT[ pos + 1 ].ToSigmoid( temperature );
                MatrixILGPU.Transpose( netLayersT[ pos + 1 ], netLayers[ pos + 1 ] );

            }
            // the output data for the error correction
            targetT.Dispose( );
            targetT = MatrixILGPU.FromArrayTranspose( outputData, accelerator );

            // first loop is writing the errors into 'gradientT'
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {   // here again target for the speed
                if ( pos == ( layersNo - 1 ) )
                    MatrixILGPU.SubtractMatrix( targetT, netLayersT[ pos ],
                        layersErrorT[ pos ] );
                else
                    MatrixILGPU.Multiply( weightsT[ pos ], layersErrorT[ pos + 1 ],
                        layersErrorT[ pos ] );
                // 'gradientT' will have it all
                MatrixILGPU.DeriveSigmoid( netLayersT[ pos ], gradientT[ pos ], temperature );
                gradientT[ pos ].MultiplySameSize( layersErrorT[ pos ] );
                // concerning 'DataNet': it is changing the learn rates and is
                // coming evaluated from both sides ( input/output layer )
                // towards the hidden layers
                gradientT[ pos ].MultiplySameSize( learnRateT[ pos ] );
                if ( normalizeData )
                    gradientT[ pos ].MultiplySameSize( learnRateTprev[ pos ] );

            }
            // now the errors will be corrected
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {
                MatrixILGPU.Multiply( gradientT[ pos ], netLayers[ pos - 1 ],
                    deltaWeights[ pos - 1 ] );
                weights[ pos - 1 ].AddMatrix( deltaWeights[ pos - 1 ] );
                MatrixILGPU.Transpose( weights[ pos - 1 ], weightsT[ pos - 1 ] );
                // a detail to question: Multiply/Add ?
                biasT[ pos ].MultiplySameSize( gradientT[ pos ] );

            }
            double errorSum = layersErrorT[layersNo - 1].MS_Sum();
            stopWatchTrain.Stop();
            timeTrain = stopWatchTrain.ToString();

            return ( errorSum );

        }   // end: Train

        /// <summary>
        /// Trains the network with the given input/output pattern.
        /// This version works on the loaded data ( from Excel ).
        /// <para>The 'mean square sum'-error is used.</para>
        /// </summary>
        /// <param name="sampleN">number of the local datarow</param>
        /// <returns>delivers the error value</returns>
        public double Train_LocalData( int sampleN )
        {
            // no data loaded, not prepared ( 'InitLocalData' ) or no such number: say it, instead of a 'NullReferenceException' ( 24.12.26 )
            if ( ( sampleN < 0 ) || ( sampleN >= localInputArrayField.Length ) || ( sampleN >= localNetLayers0.Length )
                || ( localInputArrayField[ sampleN ] == null ) || ( localNetLayers0[ sampleN ] == null ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Train_LocalData: no prepared local data with this number ( 'LoadDataFromExcel' and 'Fit_LocalData' first ), Abort!",
                        "( ( sampleN < 0 ) || ( sampleN >= localInputArrayField.Length ) || ( sampleN >= localNetLayers0.Length )" +
                        "\r\n|| ( localInputArrayField[ sampleN ] == null ) || ( localNetLayers0[ sampleN ] == null ) )" );
            if ( ( localInputArrayField[ sampleN ].Length != layersTopic[ 0 ] )
                || ( localOutputArrayField[ sampleN ].Length != layersTopic[ layersNo - 1 ] ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Train_LocalData: data has to fit to the network layers, Abort!",
                        "( ( localInputArrayField[ sampleN ].Length != layersTopic[ 0 ] )" +
                        "\r\n|| ( localOutputArrayField[ sampleN ].Length != layersTopic[ layersNo -1 ] ) )" );

            stopWatchTrain.Start();
            biasOnCpu = false;      // 'Train_LocalData' changes the GPU-side of the bias ( 19.12.26 )

            // forward the data into the input layer
            if ( !netLayers0IsLocal )
                netLayers[ 0 ].Dispose( );
            netLayers[ 0 ] = (MatrixILGPU)localNetLayers0[ sampleN ];
            netLayers0IsLocal = true;
            // no clone needed for the speed
            MatrixILGPU.Transpose( localNetLayers0[ sampleN ], netLayersT[ 0 ] );
            // now the forward step as loop over the layers starts
            for ( int pos = 0; pos < ( layersNo - 1 ); pos++ )
            {   // from here we can target for the speed
                MatrixILGPU.Multiply( weights[ pos ], netLayersT[ pos ],
                    netLayersT[ pos + 1 ] );
                netLayersT[ pos + 1 ].AddMatrix( biasT[ pos + 1 ] );
                netLayersT[ pos + 1 ].ToSigmoid( temperature );
                MatrixILGPU.Transpose( netLayersT[ pos + 1 ], netLayers[ pos + 1 ] );

            }
            // the output data for the error correction
            // targetT = (MatrixILGPU)localtargetT[ sampleN ];
            // no clone needed for the speed

            // first loop is writing the errors into 'gradientT'
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {   // here again target for the speed
                if ( pos == ( layersNo - 1 ) )
                    MatrixILGPU.SubtractMatrix( localtargetT[ sampleN ], netLayersT[ pos ],
                        layersErrorT[ pos ] );
                else
                    MatrixILGPU.Multiply( weightsT[ pos ], layersErrorT[ pos + 1 ],
                        layersErrorT[ pos ] );
                // 'gradientT' will have it all
                MatrixILGPU.DeriveSigmoid( netLayersT[ pos ], gradientT[ pos ], temperature );
                gradientT[ pos ].MultiplySameSize( layersErrorT[ pos ] );
                // concerning 'DataNet': it is changing the learn rates and is
                // coming evaluated from both sides ( input/output layer )
                // towards the hidden layers
                gradientT[ pos ].MultiplySameSize( learnRateT[ pos ] );
                if ( normalizeData )
                    gradientT[ pos ].MultiplySameSize( learnRateTprev[ pos ] );

            }
            // now the errors will be corrected
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {
                MatrixILGPU.Multiply( gradientT[ pos ], netLayers[ pos - 1 ],
                    deltaWeights[ pos - 1 ] );
                weights[ pos - 1 ].AddMatrix( deltaWeights[ pos - 1 ] );
                MatrixILGPU.Transpose( weights[ pos - 1 ], weightsT[ pos - 1 ] );
                // a detail to question: Multiply/Add ?
                biasT[ pos ].MultiplySameSize( gradientT[ pos ] );

            }
            double errorSum = layersErrorT[layersNo - 1].MS_Sum();
            stopWatchTrain.Stop();
            timeTrain = stopWatchTrain.ToString();

            return ( errorSum );

        }   // end: Train_LocalData

        // -------------------------------------     Fit

        /// <summary>
        /// Trains full epochs ( complete datasets ) and presents every data pair once to
        /// 'Train' randomly.
        /// <para>
        /// Normalizes the data automatic ( recommended ).
        /// </para>
        /// </summary>
        /// <param name="inputArrayField">input layers</param>
        /// <param name="outputArrayField">output layers</param>
        /// <param name="epochsIn">epochs to train</param>
        /// <returns>result of the training</returns>
        public string Fit( double[][] inputArrayField,
            double[][] outputArrayField, long epochsIn )
        {
            bool okData = true;
            foreach ( double[] inputArray in inputArrayField )
                okData &= ( inputArray.Length == layersTopic[ 0 ] );
            foreach ( double[] outputArray in outputArrayField )
                okData &= ( outputArray.Length == layersTopic[ layersNo - 1 ] );
            if ( !okData )
                throw new ArgumentException(
                    "FFN_ILGPU.Fit: data has to fit to the network layers, Abort!",
                        "( 'any' ( inputLayer.Length != layersTopic[ 0 ] )" +
                        "\r\n|| 'any' ( outputLayer.Length != layersTopic[ layersNo -1 ] ) )" );
            // without data pairs the normalization ( 'DataNetInit' ) and the loop have nothing to work on
            if ( ( inputArrayField.Length < 1 ) || ( inputArrayField.Length != outputArrayField.Length ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Fit: at least one data pair is needed, the same count of inputs and outputs, Abort!",
                    "( ( inputArrayField.Length < 1 ) || ( inputArrayField.Length != outputArrayField.Length ) )" );

            // 0 epochs would repeat the normalisation and give NaN as error
            if ( epochsIn < 1 )
                throw new ArgumentOutOfRangeException( nameof( epochsIn ),
                    "FFN_ILGPU.Fit: at least 1 epoch is needed, Abort!" );

            stopWatchFit.Start();

            if ( ( normalizeData ) && ( epochsNumber == 0 ) )
                DataNetInit( inputArrayField, outputArrayField );
            string text = "";
            errorSum = 0;

            Random zufall = new();
            for ( int epochsLoop = 0; epochsLoop < epochsIn; epochsLoop++ )
            {
                List<int> drawPool = new();
                for ( int drawPoolIndex = 0; drawPoolIndex < inputArrayField.Length; drawPoolIndex++ )
                {
                    drawPool.Add( drawPoolIndex );

                }
                for ( int drawPoolIndex = 0; drawPoolIndex < inputArrayField.Length; drawPoolIndex++ )
                {
                    int pos = zufall.Next(0, drawPool.Count);
                    int sampleN = drawPool[pos];
                    drawPool.RemoveAt( pos );
                    errorSum += Train(
                        inputArrayField[ sampleN ], outputArrayField[ sampleN ] );

                }
                epochsNumber++;

            }
            stopWatchFit.Stop();
            timeFit = stopWatchFit.ToString();
            errorMedian = errorSum / epochsIn;
            text = $"Fit for {epochsIn} epochs complete:\n"
                + $"epochs sum: {epochsNumber.ToString()}\n"
                + $"error sum: \t\t\t{errorSum.ToString()}\n"
                + $"medium error: \t\t{errorMedian.ToString()}\n"
                + $"error sum / epochs: \t\t{( errorSum / epochsIn ).ToString()}\n"
                + $"medium error / epochs: \t{( errorMedian / epochsIn ).ToString()}\n"
                + $"duration of this 'Fit': {timeFit}.\n"
                + "------------------------------------\n";
            // fill the lists
            listEpochs.Add( epochsNumber );
            listErrorAmount.Add( errorMedian );
            fitText = text;

            return ( text );

        }   // end: Fit

        // -------------------------------------     FitBlock

        /// <summary>
        /// The working matrices of 'TrainBlock' for one block size ( every layer ).
        /// <para>version 0.1.1, created on: 19.12.26 ( 0.1.1: 'ratesUploaded' )</para>
        /// </summary>
        sealed class BlockBuffer
        {
            /// <summary>layers ( block, nodes )</summary>
            public MatrixILGPU[] layers = null!;
            /// <summary>layers transposed ( nodes, block )</summary>
            public MatrixILGPU[] layersT = null!;
            /// <summary>errors ( block, nodes )</summary>
            public MatrixILGPU[] error = null!;
            /// <summary>gradients ( block, nodes )</summary>
            public MatrixILGPU[] gradient = null!;
            /// <summary>learn rate of the layer, repeated for every input ( block, nodes )</summary>
            public MatrixILGPU[] rate = null!;
            /// <summary>learn rate of the previous layer, repeated for every input ( block, nodes )</summary>
            public MatrixILGPU[] ratePrev = null!;
            /// <summary>bias, repeated for every input ( block, nodes )</summary>
            public MatrixILGPU[] bias = null!;
            /// <summary>target ( block, nodes of the output layer )</summary>
            public MatrixILGPU target = null!;

            /// <summary>the rows of the learn rates are on the GPU ( forgotten by 'DataNetInit' and 'SetLearningRate' )</summary>
            public bool ratesUploaded;

        }   // end: class BlockBuffer

        /// <summary>
        /// The buffers of 'TrainBlock', one set for every block size used
        /// ( the last block of an epoch is often smaller ).
        /// </summary>
        readonly Dictionary<int, BlockBuffer> blockBuffers = new( );

        /// <summary>
        /// The CPU-side of 'biasT' is the newest: after the bias step of a block ( count &gt; 1 )
        /// 'TrainBlock' takes the bias rows from it without a download ( 19.12.26 ).
        /// 'Train', 'Train_LocalData' and a block of 1 change the GPU-side and clear it.
        /// </summary>
        bool biasOnCpu = false;

        /// <summary>
        /// The learn rates changed: every block size uploads its rows again.
        /// </summary>
        void ForgetBlockRates( )
        {
            foreach ( BlockBuffer buffer in blockBuffers.Values )
                buffer.ratesUploaded = false;

        }   // end: ForgetBlockRates

        /// <summary>
        /// Delivers the buffers for a block size, they are created on the first use.
        /// </summary>
        /// <param name="block">number of patterns in the block</param>
        /// <returns>the buffers</returns>
        BlockBuffer GetBlockBuffer( int block )
        {
            if ( !blockBuffers.TryGetValue( block, out BlockBuffer? buffer ) )
            {   // new block size
                buffer = new BlockBuffer
                {
                    layers = new MatrixILGPU[ layersNo ],
                    layersT = new MatrixILGPU[ layersNo ],
                    error = new MatrixILGPU[ layersNo ],
                    gradient = new MatrixILGPU[ layersNo ],
                    rate = new MatrixILGPU[ layersNo ],
                    ratePrev = new MatrixILGPU[ layersNo ],
                    bias = new MatrixILGPU[ layersNo ],
                    target = new MatrixILGPU( accelerator, block, layersTopic[ layersNo - 1 ], 0.0 )
                };
                for ( int pos = 0; pos < layersNo; pos++ )
                {
                    buffer.layers[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );
                    buffer.layersT[ pos ] = new MatrixILGPU( accelerator, layersTopic[ pos ], block, 0.0 );
                    buffer.error[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );
                    buffer.gradient[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );
                    buffer.rate[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );
                    buffer.ratePrev[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );
                    buffer.bias[ pos ] = new MatrixILGPU( accelerator, block, layersTopic[ pos ], 0.0 );

                }
                blockBuffers[ block ] = buffer;

            }   // end: new block size

            return ( buffer );

        }   // end: GetBlockBuffer

        /// <summary>
        /// Frees the GPU memory of the buffers of 'TrainBlock'.
        /// </summary>
        void FreeBlockBuffers( )
        {
            foreach ( BlockBuffer buffer in blockBuffers.Values )
            {   // every block size
                MatrixILGPU[][] fields = { buffer.layers, buffer.layersT, buffer.error, buffer.gradient,
                    buffer.rate, buffer.ratePrev, buffer.bias };
                foreach ( MatrixILGPU[] field in fields )
                    foreach ( MatrixILGPU matrix in field )
                        matrix?.Dispose( );
                buffer.target?.Dispose( );

            }   // end: every block size
            blockBuffers.Clear( );
            biasOnCpu = false;

        }   // end: FreeBlockBuffers

        /// <summary>
        /// Writes the row ( 1, nodes ) into every row of the target ( block, nodes ):
        /// the same value for every input of the block.
        /// </summary>
        /// <param name="row">source ( 1, nodes ), its GPU-side counts</param>
        /// <param name="target">target ( block, nodes )</param>
        /// <param name="rowOnCpu">the CPU-side of the row is the newest: no download</param>
        static void RepeatRow( MatrixILGPU row, MatrixILGPU target, bool rowOnCpu = false )
        {
            if ( !rowOnCpu )
                row.SynchronizeCPU( );
            for ( int pos = 0; pos < target.sizeX; pos++ )
                for ( int node = 0; node < target.sizeY; node++ )
                    target.data[ pos, node ] = row.data[ 0, node ];
            target.SynchronizeGPU( );

        }   // end: RepeatRow

        /// <summary>
        /// Trains the network with a block of input/output patterns in one step ( batch learning ).
        /// <para>The patterns are 'inputLayers[ index[ start + k ] ]' for k = 0 .. count - 1,
        /// so 'FitBlock' can work on a shuffled order without a copy.</para>
        /// <para>The rules of 'Train' stay: forward, error and gradient are calculated for all patterns
        /// at once; the weights get the mean of the block ( 1 / count ), the bias is multiplied with the
        /// mean of its gradient over the block. With count = 1 it calculates exactly like 'Train'.</para>
        /// </summary>
        /// <param name="inputLayers">input layers</param>
        /// <param name="outputLayers">output layers</param>
        /// <param name="index">order of the patterns</param>
        /// <param name="start">first place in 'index'</param>
        /// <param name="count">number of patterns in the block</param>
        /// <returns>sum of the error values of the patterns ( each like 'Train' )</returns>
        public double TrainBlock( double[][] inputLayers, double[][] outputLayers, int[] index, int start, int count )
        {
            if ( ( count < 1 ) || ( start < 0 ) || ( start + count > index.Length ) )
                throw new ArgumentException(
                    "FFN_ILGPU.TrainBlock: the block has to be inside the index, Abort!",
                        "( ( count < 1 ) || ( start < 0 ) || ( start + count > index.Length ) )" );

            stopWatchTrain.Start();
            BlockBuffer buffer = GetBlockBuffer( count );
            int outputs = layersTopic[ layersNo - 1 ];
            for ( int pos = 0; pos < count; pos++ )
            {   // the patterns as rows of the block
                double[] inputData = inputLayers[ index[ start + pos ] ];
                double[] outputData = outputLayers[ index[ start + pos ] ];
                if ( ( inputData.Length != layersTopic[ 0 ] ) || ( outputData.Length != outputs ) )
                    throw new ArgumentException(
                        "FFN_ILGPU.TrainBlock: data has to fit to the network layers, Abort!",
                            "( ( inputData.Length != layersTopic[ 0 ] ) || ( outputData.Length != outputs ) )" );
                if ( normalizeData )
                {
                    inputData = NormInputArray( inputData );
                    outputData = NormOutputArray( outputData );
                }
                for ( int node = 0; node < inputData.Length; node++ )
                    buffer.layers[ 0 ].data[ pos, node ] = inputData[ node ];
                for ( int node = 0; node < outputs; node++ )
                    buffer.target.data[ pos, node ] = outputData[ node ];

            }   // end: the patterns as rows of the block
            buffer.layers[ 0 ].SynchronizeGPU( );
            buffer.target.SynchronizeGPU( );
            MatrixILGPU.Transpose( buffer.layers[ 0 ], buffer.layersT[ 0 ] );
            // the learn rates can be changed by 'DataNetInit' and 'SetLearningRate'
            if ( !buffer.ratesUploaded )
            {   // only after a change of the learn rates ( 19.12.26 )
                for ( int pos = 1; pos < layersNo; pos++ )
                {
                    RepeatRow( learnRateT[ pos ], buffer.rate[ pos ] );
                    if ( normalizeData )
                        RepeatRow( learnRateTprev[ pos ], buffer.ratePrev[ pos ] );

                }
                buffer.ratesUploaded = true;

            }   // end: only after a change of the learn rates
            // the forward step for all patterns at once
            for ( int pos = 0; pos < ( layersNo - 1 ); pos++ )
            {
                MatrixILGPU.Multiply( weights[ pos ], buffer.layers[ pos ], buffer.layers[ pos + 1 ] );
                RepeatRow( biasT[ pos + 1 ], buffer.bias[ pos + 1 ], biasOnCpu );
                buffer.layers[ pos + 1 ].AddMatrix( buffer.bias[ pos + 1 ] );
                buffer.layers[ pos + 1 ].ToSigmoid( temperature );
                MatrixILGPU.Transpose( buffer.layers[ pos + 1 ], buffer.layersT[ pos + 1 ] );

            }
            // first loop is writing the errors into the gradients ( like 'Train' )
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {
                if ( pos == ( layersNo - 1 ) )
                    MatrixILGPU.SubtractMatrix( buffer.target, buffer.layers[ pos ], buffer.error[ pos ] );
                else
                    MatrixILGPU.Multiply( weightsT[ pos ], buffer.error[ pos + 1 ], buffer.error[ pos ] );
                MatrixILGPU.DeriveSigmoid( buffer.layers[ pos ], buffer.gradient[ pos ], temperature );
                buffer.gradient[ pos ].MultiplySameSize( buffer.error[ pos ] );
                buffer.gradient[ pos ].MultiplySameSize( buffer.rate[ pos ] );
                if ( normalizeData )
                    buffer.gradient[ pos ].MultiplySameSize( buffer.ratePrev[ pos ] );

            }
            // now the errors will be corrected: the weights with the mean of the block
            for ( int pos = ( layersNo - 1 ); pos > 0; pos-- )
            {
                MatrixILGPU.Multiply( buffer.gradient[ pos ], buffer.layersT[ pos - 1 ], deltaWeights[ pos - 1 ] );
                if ( count > 1 )
                    deltaWeights[ pos - 1 ].MultiplyScalar( 1.0 / count );
                weights[ pos - 1 ].AddMatrix( deltaWeights[ pos - 1 ] );
                MatrixILGPU.Transpose( weights[ pos - 1 ], weightsT[ pos - 1 ] );
                if ( count == 1 )
                    biasT[ pos ].MultiplySameSize( buffer.gradient[ pos ] );
                else
                {   // the bias is multiplied with the mean of its gradient over the block
                    buffer.gradient[ pos ].SynchronizeCPU( );
                    if ( !biasOnCpu )   // else its CPU-side is the newest already
                        biasT[ pos ].SynchronizeCPU( );
                    for ( int node = 0; node < layersTopic[ pos ]; node++ )
                    {
                        double gradient = 0;
                        for ( int row = 0; row < count; row++ )
                            gradient += buffer.gradient[ pos ].data[ row, node ];
                        biasT[ pos ].data[ 0, node ] *= gradient / count;

                    }
                    biasT[ pos ].SynchronizeGPU( );

                }   // end: the bias is multiplied with the mean of its gradient over the block

            }
            biasOnCpu = ( count > 1 );      // after the bias step of a block its CPU-side is the newest
            // the error value of every pattern like 'MS_Sum' in 'Train'
            buffer.error[ layersNo - 1 ].SynchronizeCPU( );
            double errorBlock = 0;
            for ( int row = 0; row < count; row++ )
            {
                double sum = 0;
                for ( int node = 0; node < outputs; node++ )
                    sum += buffer.error[ layersNo - 1 ].data[ row, node ] * buffer.error[ layersNo - 1 ].data[ row, node ];
                errorBlock += Math.Sqrt( sum );

            }
            stopWatchTrain.Stop();
            timeTrain = stopWatchTrain.ToString();

            return ( errorBlock );

        }   // end: TrainBlock

        /// <summary>
        /// Trains full epochs like 'Fit' and presents every data pair once per epoch in random order,
        /// but in blocks of 'block' patterns ( 'TrainBlock' ).
        /// <para>block = 1: live learning, one pattern per step like 'Fit'.
        /// block &gt; 1: batch learning, the weights are changed once per block with the mean of the block.
        /// The last block of an epoch is smaller, if the number of patterns does not fit.</para>
        /// <para>Normalizes the data automatic ( recommended ).</para>
        /// </summary>
        /// <param name="inputArrayField">input layers</param>
        /// <param name="outputArrayField">output layers</param>
        /// <param name="epochsIn">epochs to train</param>
        /// <param name="block">patterns per learning step ( 1 = live learning )</param>
        /// <param name="random">random generator for the order ( for repeatable runs ), else a new one</param>
        /// <returns>result of the training</returns>
        public string FitBlock( double[][] inputArrayField, double[][] outputArrayField,
            long epochsIn, int block = 1, Random? random = null )
        {
            bool okData = true;
            foreach ( double[] inputArray in inputArrayField )
                okData &= ( inputArray.Length == layersTopic[ 0 ] );
            foreach ( double[] outputArray in outputArrayField )
                okData &= ( outputArray.Length == layersTopic[ layersNo - 1 ] );
            if ( !okData )
                throw new ArgumentException(
                    "FFN_ILGPU.FitBlock: data has to fit to the network layers, Abort!",
                        "( 'any' ( inputLayer.Length != layersTopic[ 0 ] )" +
                        "\r\n|| 'any' ( outputLayer.Length != layersTopic[ layersNo -1 ] ) )" );
            if ( ( inputArrayField.Length < 1 ) || ( inputArrayField.Length != outputArrayField.Length ) )
                throw new ArgumentException(
                    "FFN_ILGPU.FitBlock: at least one data pair is needed, the same count of inputs and outputs, Abort!",
                    "( ( inputArrayField.Length < 1 ) || ( inputArrayField.Length != outputArrayField.Length ) )" );
            if ( epochsIn < 1 )
                throw new ArgumentOutOfRangeException( nameof( epochsIn ),
                    "FFN_ILGPU.FitBlock: at least 1 epoch is needed, Abort!" );
            if ( block < 1 )
                throw new ArgumentOutOfRangeException( nameof( block ),
                    "FFN_ILGPU.FitBlock: the block has to be at least 1, Abort!" );

            stopWatchFit.Start();

            if ( ( normalizeData ) && ( epochsNumber == 0 ) )
                DataNetInit( inputArrayField, outputArrayField );
            errorSum = 0;

            random ??= new Random( );
            int[] index = new int[ inputArrayField.Length ];
            for ( int epochsLoop = 0; epochsLoop < epochsIn; epochsLoop++ )
            {   // one epoch
                // the same drawing as in 'Fit'
                List<int> drawPool = new();
                for ( int drawPoolIndex = 0; drawPoolIndex < inputArrayField.Length; drawPoolIndex++ )
                    drawPool.Add( drawPoolIndex );
                for ( int drawPoolIndex = 0; drawPoolIndex < inputArrayField.Length; drawPoolIndex++ )
                {
                    int pos = random.Next( 0, drawPool.Count );
                    index[ drawPoolIndex ] = drawPool[ pos ];
                    drawPool.RemoveAt( pos );

                }
                for ( int start = 0; start < index.Length; start += block )
                    errorSum += TrainBlock( inputArrayField, outputArrayField, index, start,
                        Math.Min( block, index.Length - start ) );
                epochsNumber++;

            }   // end: one epoch
            stopWatchFit.Stop( );
            timeFit = stopWatchFit.ToString( );
            errorMedian = errorSum / epochsIn;
            string text = $"FitBlock ( block {block} ) for {epochsIn} epochs complete:\n"
                + $"epochs sum: {epochsNumber}\n"
                + $"error sum: \t\t\t{errorSum}\n"
                + $"medium error: \t\t{errorMedian}\n"
                + $"error sum / epochs: \t\t{( errorSum / epochsIn )}\n"
                + $"medium error / epochs: \t{( errorMedian / epochsIn )}\n"
                + $"duration of this 'FitBlock': {timeFit}.\n"
                + "------------------------------------\n";
            // fill the lists
            listEpochs.Add( epochsNumber );
            listErrorAmount.Add( errorMedian );
            fitText = text;

            return ( text );

        }   // end: FitBlock

        /// <summary>
        /// Trains full epochs ( complete datasets ) and presents every data pair once to
        /// 'Train_LocalData' randomly.
        /// <para>Uses the dataset loaded with 'LoadDataFromExcel()'</para>
        /// <para>
        /// Normalizes the data automatic ( recommended ).
        /// </para>
        /// </summary>
        /// <param name="epochsIn">epochs to train</param>
        /// <returns>result of the training</returns>
        public string Fit_LocalData( long epochsIn )
        {
            // no data loaded: say it, instead of a 'NullReferenceException' ( 24.12.26 )
            if ( ( localInputArrayField[ 0 ] == null ) || ( localOutputArrayField[ 0 ] == null ) )
                throw new ArgumentException(
                    "FFN_ILGPU.Fit_LocalData: no local data loaded ( 'LoadDataFromExcel' first ), Abort!",
                        "( ( localInputArrayField[ 0 ] == null ) || ( localOutputArrayField[ 0 ] == null ) )" );
            bool okData = true;
            foreach ( double[] localInputArray in localInputArrayField )
                okData &= ( localInputArray.Length == layersTopic[ 0 ] );
            foreach ( double[] localOutputArray in localOutputArrayField )
                okData &= ( localOutputArray.Length == layersTopic[ layersNo - 1 ] );
            if ( !okData )
                throw new ArgumentException(
                    "FFN_ILGPU.Fit_LocalData: data has to fit to the network layers, Abort!",
                        "( 'any' ( localInputArray.Length != layersTopic[ 0 ] )" +
                        "\r\n|| 'any' ( localOutputArray.Length != layersTopic[ layersNo -1 ] ) )" );

            // 0 epochs would repeat the normalisation and give NaN as error
            if ( epochsIn < 1 )
                throw new ArgumentOutOfRangeException( nameof( epochsIn ),
                    "FFN_ILGPU.Fit_LocalData: at least 1 epoch is needed, Abort!" );

            stopWatchFit.Start();
            InitLocalData();        // the special call to 'DataNetInit'
            string text = "";
            errorSum = 0;

            Random zufall = new();
            for ( int epochsLoop = 0; epochsLoop < epochsIn; epochsLoop++ )
            {
                List<int> drawPool = new();
                for ( int drawPoolIndex = 0; drawPoolIndex < localInputArrayField.Length;
                        drawPoolIndex++ )
                {
                    drawPool.Add( drawPoolIndex );

                }
                for ( int drawPoolIndex = 0; drawPoolIndex < localInputArrayField.Length;
                        drawPoolIndex++ )
                {
                    int pos = zufall.Next(0, drawPool.Count);
                    int sampleN = drawPool[pos];
                    drawPool.RemoveAt( pos );
                    errorSum += Train_LocalData( sampleN );

                }
                epochsNumber++;

            }
            stopWatchFit.Stop();
            timeFit = stopWatchFit.ToString();
            errorMedian = errorSum / epochsIn;
            text = $"Fit for {epochsIn} epochs complete:\n"
                + $"epochs sum: {epochsNumber.ToString()}\n"
                + $"error sum: \t\t\t{errorSum.ToString()}\n"
                + $"medium error: \t\t{errorMedian.ToString()}\n"
                + $"error sum / epochs: \t\t{( errorSum / epochsIn ).ToString()}\n"
                + $"medium error / epochs: \t{( errorMedian / epochsIn ).ToString()}\n"
                + $"duration of this 'Fit': {timeFit}.\n"
                + "------------------------------------\n";
            // fill the lists
            listEpochs.Add( epochsNumber );
            listErrorAmount.Add( errorMedian );
            fitText = text;

            return ( text );

        }   // end: Fit_LocalData

        // -------------------------------------      DataNetInit

        /// <summary>
        /// Here the given data will be analyzed to init
        /// the 'DataNetILGPU's.
        /// </summary>
        /// <param name="dataInputArray">the input dataset</param>
        /// <param name="dataOutputArray">the output dataset</param>
        public void DataNetInit( double[][] dataInputArray,
                double[][] dataOutputArray )
        {
            bool okData = true;
            foreach ( double[] inputArray in dataInputArray )
                okData &= ( inputArray.Length == layersTopic[ 0 ] );
            foreach ( double[] outputArray in dataOutputArray )
                okData &= ( outputArray.Length == layersTopic[ layersNo - 1 ] );
            if ( !okData )
                throw new ArgumentException(
                    "FFN_ILGPU.DataNetInit: data has to fit to the network layers, Abort!",
                        "( 'any' ( inputArray.Length != layersTopic[ 0 ] )" +
                        "\r\n|| 'any' ( outputArray.Length != layersTopic[ layersNo -1 ] ) )" );

            learnRateT[ 0 ].MultiplySameSize( dNetInput.DataNetInit( dataInputArray, accelerator ) );
            learnRateT[ ( layersNo - 1 ) ].MultiplySameSize( dNetOutput.DataNetInit( dataOutputArray, accelerator ) );

            // learning values field is written for the speed
            for ( int pos = 0; pos < ( learnRateT.Length - 1 ); pos++ )
            {
                learnRateTprev[ pos + 1 ].Dispose( );
                learnRateTprev[ pos + 1 ] =
                    MatrixILGPU.Multiply( weightsLearnrates[ pos ], learnRateT[ pos ] );

            }
            ForgetBlockRates( );        // the rows of 'TrainBlock' have to be uploaded again ( 19.12.26 )

        }   // end: DataNetInit

        /// <summary>
        /// Introduces a flexible way to add/change learning
        /// values manually or even algorithmically. A new value leads
        /// to the removal of the old one and the coming active
        /// of the new one. It's always additional to internal management.
        /// <para>
        /// Possible use could be the adaption via the nets error. Program start
        /// takes a 1 as init. Value bigger than 1 is bigger correction and vice versa.
        /// </para>
        /// </summary>
        /// <param name="target">wanted manual learning value</param>
        public void SetLearningRate( double target )
        {

            // 0, negative or not a number would spoil the learning rates for good
            if ( !double.IsFinite( target ) || ( target <= 0 ) )
                throw new ArgumentOutOfRangeException( nameof( target ),
                    "FFN_ILGPU.SetLearningRate: the value has to be bigger than 0, Abort!" );

            if ( adaptLernRate )
            {
                if ( target != adaptLernRateOld )
                {
                    // learning rate field for the speed reset
                    for ( int pos = 0; pos < ( learnRateT.Length - 1 ); pos++ )
                    {
                        learnRateTprev[ pos + 1 ].MultiplyScalar( ( 1 / adaptLernRateOld ) );

                    }
                    // learning rate field for the speed set
                    for ( int pos = 0; pos < ( learnRateT.Length - 1 ); pos++ )
                    {
                        learnRateTprev[ pos + 1 ].MultiplyScalar( target );

                    }
                    adaptLernRateOld = target;

                }
                else return;

            }
            else
            {
                // learning rate field for the speed set
                for ( int pos = 0; pos < ( learnRateT.Length - 1 ); pos++ )
                {
                    learnRateTprev[ pos + 1 ].MultiplyScalar( target );

                }
                adaptLernRateOld = target;
                adaptLernRate = true;

            }
            ForgetBlockRates( );        // the rows of 'TrainBlock' have to be uploaded again ( 19.12.26 )

        }   // end: SetLearningRate

        /// <summary>
        /// Helper function for the 'font end' ( 'CanvasChart' ) to make the data
        /// seen after loading .
        /// <para>
        /// From the layers field ( int[] ) a string representation
        /// is formed.
        /// </para>
        /// </summary>
        public void ParseTopic( )
        {
            int topics = layersTopic.Length;
            string topicsText = "";
            for ( int pos = 0; pos < ( topics - 1 ); pos++ )
            {
                topicsText += layersTopic[ pos ].ToString() + ", ";

            }
            topicsText += layersTopic[ topics - 1 ].ToString() + ".";
            workingTopic = topicsText;

        }   // end: ParseTopic

        /// <summary>
        /// Counts the headers in-/outputs.
        /// </summary>
        /// <param name="headers">the loaded headers from the excel file</param>
        /// <param name="inputs">number of them</param>
        /// <param name="outputs">number of them</param>
        public static void PartsNums( string[] headers,
            ref int inputs, ref int outputs )
        {
            inputs = headers.Count( ind => ind == "input" );
            outputs = headers.Count( ind => ind == "output" );

        }   // end: PartsNums

        /// <summary>
        /// Splits the data field into two parts. Needed for
        /// the splitting of the input data read from file ( Excel ).
        /// <para>Best used with PartsNums().</para>
        /// </summary>
        /// <param name="fullData">read data´block</param>
        /// <param name="firstSize">counted inputs from headers</param>
        /// <param name="secondSize">counted outputs from headers</param>
        /// <param name="firstPart">split field beginning</param>
        /// <param name="secondPart">split field continuing</param>
        public static void PartArray( double[] fullData,
            int firstSize, int secondSize,
            ref double[] firstPart, ref double[] secondPart )
        {
            firstPart = fullData.Take( firstSize ).ToArray();
            secondPart = fullData.Skip( firstSize ).Take( secondSize ).ToArray();

        }   // end: PartArray

        /// <summary>
        /// Loads the training data from an Excel-file. Always asks
        /// for the filename with dialog.
        /// </summary>
        /// <param name="fileName">if given silent mode will be used</param>
        /// <param name="sheetNumber">the sheets number in the workbook</param>
        /// <param name="useHeaders">using a header line of cells?</param>
        /// <param name="noOfInputs">optional you give it manually</param>
        /// <param name="noOfOutputs">optional you give it manually</param>
        /// <returns>success of operation</returns>
        public bool LoadDataFromExcel( string fileName,
            int sheetNumber = 0, bool useHeaders = true,
            int noOfInputs = 0, int noOfOutputs = 0 )
        {
            bool ok = true;
            if ( fileName != "" )
                myData = new ExcelInterop( fileName, true, useHeaders, true );
            else
                myData = new ExcelInterop( "", false, useHeaders, true );
            ok = myData.workbookOpen;
            if ( !ok )
            {
                myData.ExcelInteropQuit( );
                // no 'MessageBox' here: the window shows one message, so they do not stack ( 17.12.26 )
                return ( false );

            }
            string[] headers = ["input", "output"];
            List<double[]> dataList;
            try
            {
                if ( !myData.SelectSheet( sheetNumber ) )
                    throw new ArgumentException(
                        $"FFN_ILGPU.LoadDataFromExcel: no sheet {sheetNumber}, Abort!" );
                myData.ReadDoubles();
                if ( useHeaders )
                    headers = myData.headers;
                myData.ConvertMultiDimArrayToList( myData.valuesDoubleArray, out dataList );

            }
            catch ( InvalidDataException ex )
            {   // the window shows 'ArgumentException'
                throw new ArgumentException( ex.Message, ex );

            }   // end: the window shows 'ArgumentException'
            finally
            {   // otherwise Excel keeps running
                myData.ExcelInteropQuit();

            }   // end: otherwise Excel keeps running
            double[][] doubles = dataList.ToArray();
            /*
            string message = $"doubles.Length: {doubles.Length}, "
                + $"doubles[0].Length: {doubles[0].Length}, "
                + $"doubles[0]: {doubles[..^1].ToString()}, "
                + $"doubles[0][0]: {doubles[0][0]}, ";
            //Message.Show( message );
            */
            int ins = 0;
            int outs = 0;
            if ( useHeaders )
                PartsNums( headers, ref ins, ref outs );
            else
            {
                ins = noOfInputs;
                outs = noOfOutputs;
            }
            if ( ( ins != layersTopic[ 0 ] )
                    || ( outs != layersTopic[ layersNo - 1 ] ) )
                throw new ArgumentException(
                    "FFN_ILGPU.LoadDataFromExcel: data has to fit to the network layers, Abort!",
                        "( ( ins != layersTopic[ 0 ] )" +
                        "\n|| ( outs != layersTopic[ layersNo - 1 ] ) )" );

            // every row must hold exactly the inputs and outputs of the network ( 17.12.26 ),
            // otherwise 'PartArray' fails or takes wrong columns without a message
            if ( doubles.Length == 0 )
                throw new ArgumentException(
                    "FFN_ILGPU.LoadDataFromExcel: no data rows in the sheet, Abort!",
                    "( doubles.Length == 0 )" );
            for ( int row = 0; row < doubles.Length; row++ )
                if ( doubles[ row ].Length != ins + outs )
                    throw new ArgumentException(
                        $"FFN_ILGPU.LoadDataFromExcel: data row {row + 1} has {doubles[ row ].Length} values, the network needs {ins} inputs + {outs} outputs = {ins + outs}, Abort!",
                        "( doubles[ row ].Length != ins + outs )" );

            localInputArrayField = new double[ doubles.Length ][];
            localOutputArrayField = new double[ doubles.Length ][];
            for ( int row = 0; row < doubles.Length; row++ )
            {
                PartArray( doubles[ row ], ins, outs,
                    ref localInputArrayField[ row ],
                    ref localOutputArrayField[ row ] );

            }
            localIns = ins;
            localOuts = outs;

            return ( true );

        }   // end: LoadDataFromExcel


        /// <summary>
        /// For convenience and speed the local
        /// data can now be prepared. 'Fit_LocalData'
        /// and 'Train_LocalData' can benefit from it.
        /// </summary>
        public void InitLocalData( )
        {
            int dataLength = localInputArrayField.Length;
            if ( ( normalizeData ) && ( epochsNumber == 0 ) )
                DataNetInit( localInputArrayField, localOutputArrayField );
            // the old local matrices are freed, except the one 'netLayers[ 0 ]' still points to
            foreach ( MatrixILGPU old in localNetLayers0 )
                if ( old != netLayers[ 0 ] )
                    old?.Dispose( );
            foreach ( MatrixILGPU old in localtargetT )
                old?.Dispose( );
            netLayers0IsLocal = false;
            localNetLayers0 = new MatrixILGPU[ dataLength ];
            localtargetT = new MatrixILGPU[ dataLength ];

            if ( normalizeData )
            {   // prepare the normalized speed data
                for ( int sampleN = 0; sampleN < dataLength; sampleN++ )
                {
                    localNetLayers0[ sampleN ] =
                        MatrixILGPU.FromArray(
                            NormInputArray( localInputArrayField[ sampleN ] ), accelerator );
                    localtargetT[ sampleN ] =
                        MatrixILGPU.FromArrayTranspose(
                            NormOutputArray( localOutputArrayField[ sampleN ] ), accelerator );

                }

            }   // end: prepare the normalized speed data

            if ( !normalizeData )
            {   // prepare the speed data
                for ( int sampleN = 0; sampleN < dataLength; sampleN++ )
                {
                    localNetLayers0[ sampleN ] =
                        MatrixILGPU.FromArray( localInputArrayField[ sampleN ], accelerator );
                    localtargetT[ sampleN ] =
                        MatrixILGPU.FromArrayTranspose( localOutputArrayField[ sampleN ], accelerator );

                }

            }   // end: prepare the speed data

        }   // end: InitLocalData

        // -------------------------------------      Dispose

        /// <summary>
        /// Frees the GPU memory of the network matrices ( not the local data ).
        /// 'netLayers[ 0 ]' stays, if it points to the local data.
        /// </summary>
        void FreeNetMatrices( )
        {
            MatrixILGPU[][] fields = { weights, weightsT, weightsLearnrates, deltaWeights,
                deltaWeightsT, layersErrorT, gradientT, biasT, netLayersT, learnRateT, learnRateTprev };
            foreach ( MatrixILGPU[] field in fields )
                foreach ( MatrixILGPU matrix in field )
                    matrix?.Dispose( );
            for ( int pos = ( netLayers0IsLocal ? 1 : 0 ); pos < netLayers.Length; pos++ )
                netLayers[ pos ]?.Dispose( );
            targetT?.Dispose( );
            dNetInput?.Dispose( );    // the learning values of 'DataNetInit' ( 17.12.26 )
            dNetOutput?.Dispose( );
            FreeBlockBuffers( );      // the buffers of 'TrainBlock' fit only these layers ( 19.12.26 )
            netLayers0IsLocal = false;

        }   // end: FreeNetMatrices

        /// <summary>
        /// Frees the GPU memory of all matrices of the network and of the local data.
        /// The shared accelerator stays. A second call does nothing.
        /// </summary>
        public void Dispose( )
        {
            FreeNetMatrices( );
            foreach ( MatrixILGPU matrix in localNetLayers0 )
                matrix?.Dispose( );
            foreach ( MatrixILGPU matrix in localtargetT )
                matrix?.Dispose( );

        }   // end: Dispose

    }   // end: public class FFN_ILGPU

}   // end: namespace MatrixFFN


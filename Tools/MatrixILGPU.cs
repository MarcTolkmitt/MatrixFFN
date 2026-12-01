/* ====================================================================
   Licensed to the Apache Software Foundation (ASF) under one or more
   contributor license agreements.  See the NOTICE file distributed with
   this work for Additional information regarding copyright ownership.
   The ASF licenses this file to You under the Apache License, Version 2.0
   (the "License"); you may not use this file except in compliance with
   the License.  You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using ILGPU.Runtime;
using ILGPU;
using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Media;
using ILGPU.IR;
using static System.Runtime.InteropServices.JavaScript.JSType;
using System.Windows.Media.Media3D;
using System.Security.Cryptography.X509Certificates;
using ILGPU.IR.Values;
using ILGPU.Algorithms;
using System.Windows;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// This class implements the matrix calculations for the 
    /// neuronal net. Variant for ILGPU.
    /// But these functions can be used completely freely.
    /// <para>
    /// Most important here is the multiplication of two matrices
    /// using the Falk-scheme.
    /// </para>
    /// <para>ILGPU needs additionally to the given logic the new GPU-side, where kernels 
    /// are run by calling 'Action's. For the speed you have to synchronize
    /// the CPU-side to your convenience if you use these functions freely.
    /// </para>
    /// <para>The functions are done in three different ways:</para>
    /// <para>- operation on the internal 'MatrixILGPU'</para>
    /// <para>- static Matrix function: operation on returned 'MatrixILGPU'</para>
    /// <para>- static void function: operation on targeted 'MatrixILGPU' ( best speed ) </para>
    /// <para><b>Size limits</b> ( measured 28.11.26 on SERVER25: Intel Arc B570 10 GB over OpenCL, ILGPU 1.5.3 ):</para>
    /// <para>- sizeY at most 65535: every kernel is started over the matrix ( Index2D ), and the second grid dimension
    /// of the device is limited ( Device.MaxGridSize.Y = 65535; ( 1, 65536 ) throws ArgumentOutOfRangeException
    /// "Invalid grid dimensions" ). sizeX may be up to 2,147,483,591 ( ( 1000000, 1 ) works ): put the long side into X.</para>
    /// <para>- one matrix at most the device memory ( Arc: 35000 x 35000 = 9.8 GB worked, 36500 x 36500 = 10.7 GB failed
    /// with CLException ). Fast only inside the dedicated memory: up to 7.2 GB about 800 GB/s, at 9.8 GB Windows moved
    /// 4.4 GB into shared system memory ( 224 GB/s ). Plan all matrices of a net together below ~70 % of the device memory.</para>
    /// <para>- every instance also keeps its data on the CPU ( 'data', 8 bytes per element ): the same amount of RAM.</para>
    /// <para>- speed ( measured with the shared context ): Multiply 1024 x 1024 31 ms ( CPU 'Matrix' 3.1 s ), 2048 x 2048 0.17 s ( CPU 30 s ), 4096 x 4096 1.1 s,
    /// each including the copy to the CPU. For small matrices the many single calls dominate: net { 2, 40, 20, 10, 1 }
    /// 36 ms per epoch against 0.3 ms with 'FFN' on the CPU.</para>
    /// <para>- count: all instances share one context, accelerator and the loaded kernels ( created with the first
    /// instance, ~0.5 s ); each further instance only allocates its memory ( measured: 500 instances 2 s ). Before
    /// 28.11.26 every instance created its own context ( ~50 ms; on the Intel Arc after a few hundred instances ~4 s
    /// each ). Call 'Dispose( )' to free the GPU memory of a matrix early, otherwise the GC does it.</para>
    /// <para>- other devices: the limits follow the device ( 'Device.MemorySize', 'Device.MaxGridSize' ),
    /// e.g. RTX 5060 Ti with 16 GB.</para>
    /// </summary>
    public class MatrixILGPU : IDisposable
    {
        /// <summary>
        /// created on: 19.08.2024
        /// last edit: 01.12.26
        /// 27.11.26: Kontext mit EnableAlgorithms ( ILGPU 1.5.3 braucht es für ExpF in den Kernels )
        /// 28.11.26: Größengrenzen in der Klassenbeschreibung ( gemessen auf SERVER25 )
        /// 28.11.26: Multiply-Kernel summiert lokal und weist zu ( wie 'Matrix' )
        /// 28.11.26: D9 ein gemeinsamer Kontext und Beschleuniger für alle Instanzen, Speicher je Matrix, IDisposable
        /// 28.11.26: kein accelerator.Synchronize( ) mehr nach jedem Kernel; gewartet wird beim Kopieren zur CPU ( CopyToCPU, GetAsArray2D )
        /// 28.11.26: Nullmatrix per MemSetToZero auf der GPU statt Hochladen; AddScalar/SubtractScalar ( static ) holen mit SynchronizeCPU in die vorhandene Tabelle;
        ///           Texte 'source' statt 'internal' ( statische Funktionen ), Hinweis 'Ergebnis bleibt auf der GPU'
        /// 29.11.26: Kernel AddMatrix_instance eindimensional ( Index1D, AsContiguous ): schmale Matrizen schneller, sizeY ueber 65535
        /// 30.11.26: Sigmoid-Kernel mit 'ExpDouble' statt Math.Exp ( RTX 5060 Ti, 2048 x 2048: 41 ms -> 0.7 ms ); AddBias fuer den Block
        /// 01.12.26: MS_Sum( ) summiert auf der CPU wie 'Matrix' ( vorher immer 0, die Summe kam nicht aus dem Kernel zurueck )
        /// </summary>
        public Version version = new("1.2.0");

        /// <summary>
        /// ILGPU: highest level i s the 'Context' ( GPU [ 0, ... ] )
        /// </summary>
        static Context context = null!;
        /// <summary>
        /// ILGPU: 'Context' is dependent of the 'Device' ( GPU, Emulation )
        /// </summary>
        static Device device = null!;
        /// <summary>
        /// ILGPU: working process on the device, lifetime is given from the 'Device' ( 'GarbageCollector' )
        /// </summary>
        static Accelerator accelerator = null!;

        /// <summary>
        /// data of the matrix
        /// </summary>
        public double[,] data;
        /// <summary>
        /// ILGPU: the GPU-side of 'data'
        /// </summary>
        ArrayView2D<double, Stride2D.DenseX> dataIl;
        /// <summary>
        /// X-size of the matrix
        /// </summary>
        public int sizeX;
        /// <summary>
        /// Y-size of the matrix
        /// </summary>
        public int sizeY;
        /// <summary>
        /// filename for the own saving
        /// </summary>
        public string fileName = "MatrixILGPU";

        /* 
         * Practically an 'Action' will be called like a function.
         * Logically it is serving the explicit kernel call in the field.
        */
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            double >
            actionAddScalar_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            double,
            ArrayView2D<double, Stride2D.DenseX>
            > actionAddScalar_static = null!;
        static Action<
            Index1D,
            ArrayView1D<double, Stride1D.Dense>,
            ArrayView1D<double, Stride1D.Dense>
            > actionAddMatrix_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionAddBias_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionAddMatrix_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionSubtractMatrix_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionSubtractMatrix_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionTranspose_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            double
            > actionMultiplyScalar_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            double,
            ArrayView2D<double, Stride2D.DenseX>
            > actionMultiplyScalar_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionMultiplySameSize_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionMultiplySameSize_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>,
            int,
            ArrayView2D<double, Stride2D.DenseX>
            > actionMultiply_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>
            > actionToSigmoid_instance = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionToSigmoid_static = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            ArrayView2D<double, Stride2D.DenseX>
            > actionDeriveSigmoid_any = null!;
        static Action<
            Index2D,
            ArrayView2D<double, Stride2D.DenseX>,
            double
            > actionMeanSquare_any = null!;

        /* ------------------------------ D9: gemeinsamer Motor ( SERVER25, 28.11.26 )
         *  - vorher erzeugte jeder Konstruktor Context und Accelerator und lud 18 Kernels ( ~50 ms je Matrix;
         *    Intel Arc ueber OpenCL: nach einigen hundert Erzeugungen Treiberbremse ~4 s je Kontext; RTX 5060 Ti:
         *    "out of memory" ). Zudem liefen Kernels des einen Accelerators auf Speicher eines anderen.
         *  - jetzt: ein Context, ein Accelerator, Kernels einmal geladen, fuer alle 'MatrixILGPU' des Programms
         *  - jede Matrix haelt nur ihren GPU-Speicher ( 'dataBuffer' ): Dispose gibt ihn frei, sonst der GC
        */

        /// <summary>
        /// D9: Pufferobjekt des GPU-Speichers ( 'dataIl' ist seine Sicht ), freigegeben von Dispose.
        /// </summary>
        MemoryBuffer2D<double, Stride2D.DenseX>? dataBuffer;

        /// <summary>
        /// D9: Sperre fuer das einmalige Anlegen des Motors.
        /// </summary>
        static readonly object engineLock = new( );

        /// <summary>
        /// D9: legt Context, Accelerator und Kernels beim ersten Gebrauch einmal an ( threadsicher ).
        /// </summary>
        static void EnsureEngine( )
        {
            if ( Volatile.Read( ref accelerator ) is not null )
                return;
            lock ( engineLock )
            {   // nur der erste Aufruf baut den Motor
                if ( accelerator is not null )
                    return;
                context = Context.Create( builder => builder.Default( ).EnableAlgorithms( ) );
                device = context.GetPreferredDevice( false );
                accelerator = device.CreateAccelerator( context );
                
                // definition of the 'Action's -> loading of the kernel functions
                    actionAddScalar_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        double
                        >( AddScalar_instance_Kernel );
                    actionAddScalar_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        double,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( AddScalar_static_Kernel );
                    actionAddMatrix_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index1D,
                        ArrayView1D<double, Stride1D.Dense>,
                        ArrayView1D<double, Stride1D.Dense>
                        >( AddMatrix_instance_Kernel );
                    actionAddBias_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( AddBias_instance_Kernel );
                    actionAddMatrix_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( AddMatrix_static_Kernel );
                    actionSubtractMatrix_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( SubtractMatrix_instance_Kernel );
                    actionSubtractMatrix_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( SubtractMatrix_static_Kernel );
                    actionTranspose_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( Transpose_static_Kernel );
                    actionMultiplyScalar_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        double
                        >( MultiplyScalar_instance_Kernel );
                    actionMultiplyScalar_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        double,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( MultiplyScalar_static_Kernel );
                    actionMultiplySameSize_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( MultiplySameSize_instance_Kernel );
                    actionMultiplySameSize_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( MultiplySameSize_static_Kernel );
                    actionMultiply_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>,
                        int,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( Multiply_static_Kernel );
                    actionToSigmoid_instance = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( ToSigmoid_instance_Kernel );
                    actionToSigmoid_static = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( ToSigmoid_static_Kernel );
                    actionDeriveSigmoid_any = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        ArrayView2D<double, Stride2D.DenseX>
                        >( DeriveSigmoid_any_Kernel );
                    actionMeanSquare_any = accelerator.LoadAutoGroupedStreamKernel<
                        Index2D,
                        ArrayView2D<double, Stride2D.DenseX>,
                        double
                        >( MeanSquare_any_Kernel );
            }   // ende: nur der erste Aufruf baut den Motor

        }   // Ende: void EnsureEngine

        /// <summary>
        /// D9: GPU-Speicher fuer [ sizeX, sizeY ] anlegen; ein vorhandener Puffer wird vorher freigegeben.
        /// </summary>
        void AllocateGpu( )
        {
            dataBuffer?.Dispose( );
            dataBuffer = accelerator.Allocate2DDenseX<double>( new Index2D( sizeX, sizeY ) );
            dataIl = dataBuffer.View;

        }   // Ende: void AllocateGpu

        /// <summary>
        /// D9: gibt den GPU-Speicher dieser Matrix frei ( Context und Accelerator bleiben fuer die anderen ).
        /// </summary>
        public void Dispose( )
        {
            dataBuffer?.Dispose( );
            dataBuffer = null;
            GC.SuppressFinalize( this );

        }   // Ende: void Dispose
        // -----------------------------------        the constructors

        /// <summary>
        /// parameterless constructor 
        /// </summary>
        public MatrixILGPU( )
        {
            // ILGPU: gemeinsamer Motor ( D9, 28.11.26 )
            EnsureEngine( );

            // minimal matrix [ 1 x 1 ]
            sizeX = 1;
            sizeY = 1;
            data = new double[ sizeX, sizeY ];

            // creation of the data object on the GPU
            AllocateGpu( );
            dataIl.CopyFromCPU( data );

        }   // end: MatrixILGPU ( constructor )

        /// <summary>
        /// constructor, filling the 'MatrixILGPU' with random
        /// values between [ -1, 1 ].
        /// <para>You can use your own spans.</para>
        /// </summary>
        /// <param name="inX">X-size of the 'MatrixILGPU'</param>
        /// <param name="inY">Y-size of the 'MatrixILGPU'</param>
        /// <param name="min">lower threshold for the random numbers</param>
        /// <param name="max">upper threshold for the random numbers</param>
        public MatrixILGPU( int inX, int inY, double min, double max )
        {
            // ILGPU: gemeinsamer Motor ( D9, 28.11.26 )
            EnsureEngine( );

            Random zufall = new();

            sizeX = inX;
            sizeY = inY;
            data = new double[ sizeX, sizeY ];
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    data[ posX, posY ] =
                        min + ( zufall.NextDouble() * ( max - min ) );

                }

            }
            // creation of the data object on the GPU
            AllocateGpu( );
            dataIl.CopyFromCPU( data );

        }   // end: MatrixILGPU ( constructor )

        /// <summary>
        /// constructor setting a special value for all elements.
        /// <para>The fastest done is the zero-matrix.</para>
        /// </summary>
        /// <param name="inX">X-size of the 'MatrixILGPU'</param>
        /// <param name="inY">Y-size of the 'MatrixILGPU'</param>
        /// <param name="val">your element value</param>
        public MatrixILGPU( int inX, int inY, double val = 0 )
        {
            // ILGPU: gemeinsamer Motor ( D9, 28.11.26 )
            EnsureEngine( );

            sizeX = inX;
            sizeY = inY;
            data = new double[ sizeX, sizeY ];
            if ( val != 0 )
                for ( int posX = 0; posX < sizeX; posX++ )
                {
                    for ( int posY = 0; posY < sizeY; posY++ )
                    {
                        data[ posX, posY ] = val;

                    }

                }
            // creation of the data object on the GPU
            AllocateGpu( );
            if ( val == 0 )
                // 28.11.26: the zero matrix is set on the GPU itself, no upload ( 'data' is already 0 )
                dataIl.AsContiguous( ).MemSetToZero( );
            else
                dataIl.CopyFromCPU( data );

        }   // end: MatrixILGPU ( constructor )

        /// <summary>
        /// This constructor loads his data from a BinaryReader
        /// and initializes himself with them.
        /// </summary>
        /// <param name="reader">a 'BinaryReader'</param>
        public MatrixILGPU( BinaryReader reader )
        {
            // ILGPU: gemeinsamer Motor ( D9, 28.11.26 )
            EnsureEngine( );

            sizeX = 1;
            sizeY = 1;
            data = new double[sizeX, sizeY];
            // creation of the data object on the GPU
            AllocateGpu( );


            LoadDataFromReader( reader );

        }   // end: Matrix ( constructor )

        // -------------------------------------        output functions

        /// <summary>
        /// standard output of the 'MatrixILGPU'.
        /// </summary>
        /// <returns>string representation of the 'MatrixILGPU'</returns>
        override
        public string ToString( )
        {
            SynchronizeCPU();
            string meldung = $"Output of the 'MatrixILGPU' [ {sizeX}, {sizeY} ]\n";
            string text;
            for ( int posY = 0; posY < sizeY; posY++ )
            {
                text = "[ ";
                for ( int posX = 0; posX < sizeX; posX++ )
                    text += data[ posX, posY ] + " ";
                text += "]\n";
                meldung += text;

            }
            meldung += "--------------------------------------------------\n";
            return ( meldung );

        }   // end: ToString

        /// <summary>
        /// Gives the 'MatrixILGPU' via ToString() to standard output.
        /// </summary>
        public void Print( )
        {
            System.Console.WriteLine( ToString() );

        }   // end: Print

        // --------------------------------------------     the ADDS

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: add the 'value' to each element
        /// of the internal 'MatrixILGPU'.
        /// <para>Update 28.11.26: the result stays on the GPU; call 'SynchronizeCPU( )' before reading 'data'.</para>
        /// </summary>
        /// <param name="value">value to add</param>
        public void AddScalar( double value )
        {
            // the 'Action' runs the kernel with the given parameters ( index, ... ) on the GPU
            actionAddScalar_instance( dataIl.Extent.ToIntIndex(), dataIl, value );

        }   // end: AddScalar

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="gpuMat">GPU's dataIL</param>
        /// <param name="value">one Scalar</param>
        static void AddScalar_instance_Kernel(
            Index2D index,
            ArrayView2D<double, Stride2D.DenseX> gpuMat,
            double value )
        {
            gpuMat[ index.X, index.Y ] += value;

        }   // end: AddScalar_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Add the 'value' to each element
        /// of the source 'MatrixILGPU'.
        /// </summary>
        /// <param name="matrix">source</param>
        /// <param name="value">value to add</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU AddScalar( MatrixILGPU matrix, double value )
        {
            MatrixILGPU temp = new( matrix.sizeX, matrix.sizeY );

            actionAddScalar_static(
                matrix.dataIl.Extent.ToIntIndex(),
                matrix.dataIl,
                value,
                temp.dataIl );

            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: AddScalar

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="gpuMat">GPU's dataIL</param>
        /// <param name="value">one scalar</param>
        /// <param name="resMat">result GPU's dataIL</param>
        static void AddScalar_static_Kernel(
            Index2D index,
            ArrayView2D<double, Stride2D.DenseX> gpuMat,
            double value,
            ArrayView2D<double, Stride2D.DenseX> resMat
            )
        {
            resMat[ index.X, index.Y ] =
                gpuMat[ index.X, index.Y ] + value;

        }   // end: AddScalar_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Add the 'value' to each element
        /// of the source 'MatrixILGPU' and delivers the result
        /// to the target 'MatrixILGPU' ( best speed ).
        /// <para>Update 28.11.26: the result stays on the GPU; call 'SynchronizeCPU( )' before reading 'data'.</para>
        /// </summary>
        /// <param name="source">source</param>
        /// <param name="value">value to add</param>
        /// <param name="target">reference to the target</param>
        public static void AddScalar_Target( MatrixILGPU source, double value, MatrixILGPU target )
        {
            if ( ( source.sizeX != target.sizeX )
                    || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.AddScalar_Target: different sizes of the matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );

            actionAddScalar_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                value,
                target.dataIl );

        }   // end: AddScalar_Target

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Adds a same sized 'MatrixILGPU' to the internal.
        /// </summary>
        /// <param name="m">that to add one</param>
        public void AddMatrix( MatrixILGPU m )
        {
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.AddMatrix: different sizes of the matrices, Abort!",
                    "( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )" );

            actionAddMatrix_instance(
                dataIl.AsContiguous().Extent.ToIntIndex(),
                dataIl.AsContiguous(),
                m.dataIl.AsContiguous() );

        }   // end: AddMatrix

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the connected memory of the 'MatrixILGPU'</param>
        /// <param name="intern">the internal ones 'dataIL'</param>
        /// <param name="source">source 'dataIL'</param>
        public static void AddMatrix_instance_Kernel(
            Index1D index,
            ArrayView1D<double, Stride1D.Dense> intern,
            ArrayView1D<double, Stride1D.Dense> source
            )
        {
            intern[ index ] += source[ index ];

        }   // end: AddMatrix_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'block': the internal one holds many patterns side by side.
        /// </para>
        /// in terms of content: adds the bias column ( 1, sizeY ) to every column of the block.
        /// <para>SpeedUp ( found in this project, 30.11.26 ): makes the block of x possible, see 'FFN_ILGPU.PredictBlock'.</para>
        /// </summary>
        /// <param name="bias">the bias, sizeX = 1 and same sizeY</param>
        public void AddBias( MatrixILGPU bias )
        {
            if ( ( bias.sizeX != 1 ) || ( sizeY != bias.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.AddBias: the bias has to be ( 1, sizeY ), Abort!",
                    "( ( bias.sizeX != 1 ) || ( sizeY != bias.sizeY ) )" );

            actionAddBias_instance(
                dataIl.Extent.ToIntIndex(),
                dataIl,
                bias.dataIl );

        }   // end: AddBias

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="matrix">the 'dataIL' ( block, nodes )</param>
        /// <param name="bias">the bias 'dataIL' ( 1, nodes )</param>
        public static void AddBias_instance_Kernel(
            Index2D index,
            ArrayView2D<double, Stride2D.DenseX> matrix,
            ArrayView2D<double, Stride2D.DenseX> bias
            )
        {
            matrix[ index.X, index.Y ] += bias[ 0, index.Y ];

        }   // end: AddBias_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Adds two same sized 'MatrixILGPU's.
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <returns>resulting 'MatrixILGPU'</returns>
        public static MatrixILGPU AddMatrix( MatrixILGPU m1, MatrixILGPU m2 )
        {
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.AddMatrix: different sizes of the matrices, Abort!",
                        "( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )" );

            MatrixILGPU temp = new( m1.sizeX, m1.sizeY, 0 );

            actionAddMatrix_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                temp.dataIl );

            temp.data = temp.dataIl.GetAsArray2D();

            return ( temp );

        }   // end: AddMatrix

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="source1">source 'MatrixILGPU' 1</param>
        /// <param name="source2">source 'MatrixILGPU' 2</param>
        /// <param name="target">target 'MatrixILGPU'</param>
        public static void AddMatrix_static_Kernel(
            Index2D index,
            ArrayView2D<double, Stride2D.DenseX> source1,
            ArrayView2D<double, Stride2D.DenseX> source2,
            ArrayView2D<double, Stride2D.DenseX> target
            )
        {

            target[ index.X, index.Y ] =
                  source1[ index.X, index.Y ] +
                  source2[ index.X, index.Y ];


        }   // end: AddMatrix_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Adds two same sized 'MatrixILGPU's.
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <param name="target">target 'MatrixILGPU'</param>

        public static void AddMatrix_target( MatrixILGPU m1, MatrixILGPU m2, MatrixILGPU target )
        {
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixILGPU.AddMatrix_target: different sizes of the matrices, Abort!",
                    "( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )\r\n" +
                    "|| ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )\r\n" +
                    "|| ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )" );

            actionAddMatrix_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                target.dataIl );

        }   // end: AddMatrix_target

        // ------------------------------------------------        the SUBTRACTS

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: subtracts the 'value' from each element
        /// of the internal 'MatrixILGPU'.
        /// <para>Update 28.11.26: the result stays on the GPU; call 'SynchronizeCPU( )' before reading 'data'.</para>
        /// </summary>
        /// <param name="value">value to subtract</param>
        public void SubtractScalar( double value )
        {
            actionAddScalar_instance( dataIl.Extent.ToIntIndex(), dataIl, -value );

        }   // end: SubtractScalar

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Subtracts the 'value' from each element
        /// of the source 'MatrixILGPU'.
        /// </summary>
        /// <param name="matrix">source</param>
        /// <param name="value">value to subtract</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU SubtractScalar( MatrixILGPU matrix, double value )
        {
            MatrixILGPU temp = new( matrix.sizeX, matrix.sizeY );

            actionAddScalar_static(
                matrix.dataIl.Extent.ToIntIndex(),
                matrix.dataIl,
                -value,
                temp.dataIl );

            temp.SynchronizeCPU( );

            return ( temp );

        }   // end: SubtractScalar

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Subtracts the 'value' from each element
        /// of the source 'MatrixILGPU' and 
        /// delivers the target ( best speed ).
        /// <para>Update 28.11.26: the result stays on the GPU; call 'SynchronizeCPU( )' before reading 'data'.</para>
        /// </summary>
        /// <param name="source">source 'MatrixILGPU'</param>
        /// <param name="value">value to subtract</param>
        /// <param name="target">target 'MatrixILGPU'</param>
        public static void SubtractScalar_Target( MatrixILGPU source, double value, MatrixILGPU target )
        {
            if ( ( source.sizeX != target.sizeX )
                    || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.SubtractScalar_Target: different sizes of the matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );

            actionAddScalar_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                -value,
                target.dataIl );

        }   // end: SubtractScalar_Target

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: subtracts a even sized 'MatrixILGPU' from the internal one.
        /// </summary>
        /// <param name="m">the to subtract 'Matrix'</param>
        public void SubtractMatrix( MatrixILGPU m )
        {
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.SubtractMatrix: different sizes of the matrices, Abort!",
                    "( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )" );

            actionSubtractMatrix_instance(
                dataIl.Extent.ToIntIndex(),
                dataIl,
                m.dataIl );

        }   // end: SubtractMatrix

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="intern">internal's 'dataIL'</param>
        /// <param name="source">source's 'dataIL'</param>
        public static void SubtractMatrix_instance_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> intern,
                ArrayView2D<double, Stride2D.DenseX> source
            )
        {
            intern[ index.X, index.Y ] -= source[ index.X, index.Y ];

        }   // end: SubtractMatrix_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Subtraction of two 'MatrixILGPU's.
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU SubtractMatrix( MatrixILGPU m1, MatrixILGPU m2 )
        {
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.SubtractMatrix: different sizes of the matrices, Abort!",
                        "shape( m1 ) != shape( m2 )" );

            MatrixILGPU temp = new( m1.sizeX, m1.sizeY );

            actionSubtractMatrix_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                temp.dataIl );

            temp.data = temp.dataIl.GetAsArray2D();

            return ( temp );

        }   // end: SubtractMatrix


        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="source1">'dataIL' 1</param>
        /// <param name="source2">dataIL' 2</param>
        /// <param name="target">target's 'dataIL'</param>
        public static void SubtractMatrix_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source1,
                ArrayView2D<double, Stride2D.DenseX> source2,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            target[ index.X, index.Y ] =
                        source1[ index.X, index.Y ] -
                        source2[ index.X, index.Y ];

        }   // end:Subtract_MatrixKernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Subtraction of two 'MatrixILGPU's.
        /// </summary>
        /// <param name="m1">'dataIL' 1</param>
        /// <param name="m2">'dataIL' 2</param>
        /// <param name="target">target 'dataIL'</param>
        public static void SubtractMatrix( MatrixILGPU m1, MatrixILGPU m2, MatrixILGPU target )
        {
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixILGPU.SubtractMatrix: different sizes of the matrices, Abort!",
                    "( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )\r\n" +
                    "|| ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )\r\n" +
                    "|| ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )" );

            actionSubtractMatrix_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                target.dataIl );

        }   // end: SubtractMatrix

        // -------------------------------------------------       the TRANSPOSES

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">"2D-position in the 'MatrixILGPU'</param>
        /// <param name="source">´source 'dataIL'</param>
        /// <param name="target">target 'dataIL'</param>
        public static void Transpose_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            target[ index.Y, index.X ] = source[ index.X, index.Y ];

        }   // end: Transpose_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: transposes the 'MatrixILGPU'.
        /// </summary>
        /// <param name="m">input 'MatrixILGPU'</param>
        /// <returns>result 'MatrixILGPU' [ m.sizeY, m.sizeX ]</returns>
        public static MatrixILGPU Transpose( MatrixILGPU m )
        {
            MatrixILGPU temp = new( m.sizeY, m.sizeX );

            actionTranspose_static(
                m.dataIl.Extent.ToIntIndex(),
                m.dataIl,
                temp.dataIl );

            return ( temp );

        }   // end: Transpose

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Transposes the 'MatrixILGPU'.
        /// </summary>
        /// <param name="source">input 'MatrixILGPU'</param>
        /// <param name="target">'MatrixILGPU' [ m.sizeY, m.sizeX ]</param>
        public static void Transpose( MatrixILGPU source, MatrixILGPU target )
        {
            if ( ( source.sizeX != target.sizeY )
                || ( source.sizeY != target.sizeX ) )
                throw new ArgumentException(
                    "MatrixILGPU.Transpose: incompatible sizes of the two matrices, Abort!",
                    "( ( source.sizeX != target.sizeY )\r\n" +
                    "|| ( source.sizeY != target.sizeX ) )" );

            actionTranspose_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                target.dataIl );

        }   // end: Transpose

        // ------------------------------------------------------    die MULTIPLYS

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: multiplies every matrix element with a value.
        /// </summary>
        /// <param name="value">the multiplication's value</param>
        public void MultiplyScalar( double value )
        {
            actionMultiplyScalar_instance(
                dataIl.Extent.ToIntIndex(),
                dataIl,
                value );

        }   // end: MultiplyScalar

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="intern">the internal 'dataIL'</param>
        /// <param name="value">scalar value for the multiplication</param>
        public static void MultiplyScalar_instance_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> intern,
                double value ) 
        {
            intern[ index.X, index.Y ] *= value;

        }   // end: MultiplyScalar_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: multiplies every matrix element with a value.
        /// </summary>
        /// <param name="source">source 'MatrixILGPU'</param>
        /// <param name="value">the multiplication's value</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU MultiplyScalar( MatrixILGPU source, double value )
        {
            MatrixILGPU target = new(source.sizeX, source.sizeY, 0);

            actionMultiplyScalar_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                value,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: MultiplyScalar

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="source">source 'dataIL'</param>
        /// <param name="value">scalar value for the multiplication</param>
        /// <param name="target">target 'dataIL'</param>
        public static void MultiplyScalar_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source,
                double value,
                ArrayView2D<double, Stride2D.DenseX> target
           )
        {
            target[ index.X, index.Y ] =
                source[ index.X, index.Y ] * value;

        }   // end: MultiplyScalar_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: multiplies every matrix element with a value and
        /// delivers it into the target'MatrixILGPU' ( best speed ).
        /// </summary>
        /// <param name="source">source 'MatrixILGPU'</param>
        /// <param name="value">the multiplication's value</param>
        /// <param name="target">target 'MatrixILGPU'</param>
        public static void MultiplyScalar( MatrixILGPU source, double value,
            MatrixILGPU target )
        {
            if ( ( source.sizeX != target.sizeX )
                || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.MultiplyScalar: incompatible sizes of the two matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );

            actionMultiplyScalar_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                value,
                target.dataIl );

        }   // end: MultiplyScalar

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: multiplies the input 'MatrixILGPU' to the internal if 
        /// they have the same size.
        /// </summary>
        /// <param name="m">input 'MatrixILGPU'</param>
        public void MultiplySameSize( MatrixILGPU m )
        {
            if ( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.MultiplySameSize: incompatible sizes of the two matrices, Abort!",
                    "( ( sizeX != m.sizeX ) || ( sizeY != m.sizeY ) )" );

            actionMultiplySameSize_instance(
                dataIl.Extent.ToIntIndex(),
                dataIl,
                m.dataIl );

        }   // end: MultiplySameSize

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="intern">internal 'dataIL'</param>
        /// <param name="source">source 'dataIL'</param>
        public static void MultiplySameSize_instance_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> intern,
                ArrayView2D<double, Stride2D.DenseX> source
            )
        {
            intern[ index.X, index.Y ] *= source[ index.X, index.Y ];

        }   // end: MultiplySameSize_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Multiplies the input 'MatrixILGPU' to the internal if 
        /// they have the same size.
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU MultiplySameSize( MatrixILGPU m1, MatrixILGPU m2 )
        {
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.MultiplySameSize: incompatible sizes of the two matrices, Abort!",
                        "shape( m1 ) != shape( m2 )" );

            MatrixILGPU target = new( m1.sizeX, m1.sizeY, 0 );

            actionMultiplySameSize_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: MultiplySameSize

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="source1">'dataIL' 1</param>
        /// <param name="source2">'dataIL' 2</param>
        /// <param name="target">target 'dataIL'</param>
        public static void MultiplySameSize_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source1,
                ArrayView2D<double, Stride2D.DenseX> source2,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            target[ index.X, index.Y ] = source1[ index.X, index.Y ] 
                    * source2[ index.X, index.Y ];

        }   // end: MultiplySameSize_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Multiplies the input 'MatrixILGPU' to the internal if 
        /// they have the same size. Result will be written
        /// into the target 'MatrixILGPU' ( best speed ).
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <param name="target">target 'MatrixILGPU'</param>
        public static void MultiplySameSize( MatrixILGPU m1, MatrixILGPU m2,
                MatrixILGPU target )
        {
            bool weiter = true;
            if ( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )
                weiter = false;
            if ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )
                weiter = false;
            if ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixILGPU.MultiplySameSize: incompatible sizes of the three matrices, Abort!",
                        "( ( m1.sizeX != m2.sizeX ) || ( m1.sizeY != m2.sizeY ) )\r\n" +
                        "|| ( ( m1.sizeX != target.sizeX ) || ( m1.sizeY != target.sizeY ) )\r\n" +
                        "|| ( ( target.sizeX != m2.sizeX ) || ( target.sizeY != m2.sizeY ) )" );

            actionMultiplySameSize_static(
                m1.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                target.dataIl );

        }   // end: MultiplySameSize

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: the heart piece: the 'crossproduct' using the Falk-scheme 
        /// on both 'MatrixILGPU's.
        /// <para>
        /// Info: ( m1.sizeX == m2.sizeY ) 'AND' target[ m2.sizeX, m1.sizeY ]
        /// </para>
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <returns>result 'MatrixILGPU'</returns>
        public static MatrixILGPU Multiply( MatrixILGPU m1, MatrixILGPU m2 )
        {
            if ( m1.sizeX != m2.sizeY )
                throw new ArgumentException(
                    "MatrixILGPU.Multiply: relational side of both 'MatrixILGPU's must be the same, Abort!",
                        "m1.sizeX != m2.sizeY" );
 
            MatrixILGPU target = new(m2.sizeX, m1.sizeY, 0);

            actionMultiply_static(
                target.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                m1.sizeX,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: Multiply

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="m1">'dataIL' 1</param>
        /// <param name="m2">'dataIL' 2</param>
        /// <param name="kante">length of the relational side</param>
        /// <param name="target">target 'dataIL'</param>
        public static void Multiply_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> m1,
                ArrayView2D<double, Stride2D.DenseX> m2,
                int kante,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            // relational side's length must be given
            // 28.11.26: sum locally and assign, like 'Matrix.Multiply' ( before: '+=' onto the target,
            // which was never cleared, so the old content stayed in the result )
            double sum = 0;
            for ( int zeiger = 0; zeiger < kante; zeiger++ )
            {
                sum +=
                    m1[ zeiger, index.Y ]
                    * m2[ index.X, zeiger ];

            }
            target[ index.X, index.Y ] = sum;

        }   // end: Multiply_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: the heart piece: the 'crossproduct' using the Falk-scheme 
        /// on both 'MatrixILGPU's. Delivers to a target 'MatrixILGPU' ( best speed ).
        /// <para>
        /// Info: ( m1.sizeX == m2.sizeY ) 'AND' target[ m2.sizeX, m1.sizeY ]
        /// </para>
        /// </summary>
        /// <param name="m1">'MatrixILGPU' 1</param>
        /// <param name="m2">'MatrixILGPU' 2</param>
        /// <param name="target">result 'MatrixILGPU'</param>
        public static void Multiply( MatrixILGPU m1, MatrixILGPU m2,
                MatrixILGPU target )
        {
            bool weiter = true;
            if ( m1.sizeX != m2.sizeY )
                weiter = false;
            if ( target.sizeX != m2.sizeX )
                weiter = false;
            if ( target.sizeY != m1.sizeY )
                weiter = false;
            if ( !weiter )
                throw new ArgumentException(
                    "MatrixILGPU.Multiply: relational side of the three 'MatrixILGPU's must be the same, Abort!",
                        "( m1.sizeX != m2.sizeY ) || ( target.sizeX != m2.sizeX ) || ( target.sizeY != m1.sizeY )" );

            actionMultiply_static(
                target.dataIl.Extent.ToIntIndex(),
                m1.dataIl,
                m2.dataIl,
                m1.sizeX,
                target.dataIl );

        }   // end: Multiply

        // ----------------------------------------------       the SIGMOIDS

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: activation function is the unsymmetrical logistic function - 
        /// the internal 'MatrixILGPU' will be altered.
        /// </summary>
        public void ToSigmoid( )
        {

            actionToSigmoid_instance(
                dataIl.Extent.ToIntIndex(),
                dataIl );

        }   // end: ToSigmoid

        /// <summary>
        /// ILGPU: exponential function for the kernels: exp( x ) = 2^k * exp( r ) with a polynom
        /// of grade 13 for | r | smaller than 0.35. Math.Exp in double is very slow on the device.
        /// <para>SpeedUp ( found in this project, 30.11.26, RTX 5060 Ti, 2048 x 2048 ): sigmoid 41 ms -> 0.7 ms, more exact than Math.Exp.</para>
        /// </summary>
        /// <param name="x">the exponent</param>
        /// <returns>exp( x )</returns>
        static double ExpDouble( double x )
        {
            if ( x > 709.0 )
                return ( double.PositiveInfinity );
            if ( x < -708.0 )
                return ( 0.0 );
            double kd = x * 1.4426950408889634;
            long k = ( long ) ( ( kd < 0 ) ? ( kd - 0.5 ) : ( kd + 0.5 ) );
            double r = ( x - ( k * 0.693147180369123816490 ) ) - ( k * 1.90821492927058770002e-10 );
            double sum = 1.6059043836821613e-10;      // 1 / 13!
            sum = ( sum * r ) + 2.0876756987868099e-9;
            sum = ( sum * r ) + 2.5052108385441720e-8;
            sum = ( sum * r ) + 2.7557319223985893e-7;
            sum = ( sum * r ) + 2.7557319223985888e-6;
            sum = ( sum * r ) + 2.4801587301587302e-5;
            sum = ( sum * r ) + 1.9841269841269841e-4;
            sum = ( sum * r ) + 1.3888888888888889e-3;
            sum = ( sum * r ) + 8.3333333333333332e-3;
            sum = ( sum * r ) + 4.1666666666666664e-2;
            sum = ( sum * r ) + 1.6666666666666666e-1;
            sum = ( sum * r ) + 0.5;
            sum = ( sum * r ) + 1;
            sum = ( sum * r ) + 1;
            return ( sum * Interop.IntAsFloat( ( ulong ) ( k + 1023 ) << 52 ) );

        }   // end: ExpDouble

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="matrix">the 'dataIL'</param>
        public static void ToSigmoid_instance_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> matrix
            )
        {
            matrix[ index.X, index.Y ] =
                        1 / ( 1 + ExpDouble( -matrix[ index.X, index.Y ] ) );

        }   // end: ToSigmoid_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: activation function is the unsymmetrical logistic function - 
        /// returns the result 'MatrixILGPU'.
        /// </summary>
        /// <param name="source">input 'MatrixILGPU'</param>
        /// <returns>the sigmoid result 'MatrixILGPU'</returns>
        public static MatrixILGPU ToSigmoid( MatrixILGPU source )
        {
            MatrixILGPU target = new( source.sizeX, source.sizeY, 0 );

            actionToSigmoid_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: ToSigmoid

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="source">source 'dataIL'</param>
        /// <param name="target">result 'dataIL'</param>
        public static void ToSigmoid_static_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            target[ index.X, index.Y ] =
                        1 / ( 1 + ExpDouble( -source[ index.X, index.Y ] ) );

        }   // end: ToSigmoid_static_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Activation function is the unsymmetrical logistic function - 
        /// returns the result 'Matrix' into target ( best speed ).
        /// </summary>
        /// <param name="source">input 'Matrix'</param>
        /// <param name="target">the sigmoid result 'Matrix'</param>
        public static void ToSigmoid( MatrixILGPU source, MatrixILGPU target )
        {
            if ( ( source.sizeX != target.sizeX )
                || ( source.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.ToSigmoid: incompatible sizes of the two matrices, Abort!",
                    "( ( source.sizeX != target.sizeX )\r\n" +
                    "|| ( source.sizeY != target.sizeY ) )" );

            actionToSigmoid_static(
                source.dataIl.Extent.ToIntIndex(),
                source.dataIl,
                target.dataIl );

        }   // end: ToSigmoid

        // ----------------------------------------------       the DERIVES

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: derives the internal 'MatrixILGPU'. Makes only sense 
        /// after 'ToSigmoid'.
        /// </summary>
        /// <returns>sigmoid derived 'MatrixILGPU'</returns>
        public MatrixILGPU DeriveSigmoid( )
        {
            MatrixILGPU target = new(sizeX, sizeY, 0);

            actionDeriveSigmoid_any(
                dataIl.Extent.ToIntIndex(),
                dataIl,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: DeriveSigmoid

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in the 'MatrixILGPU'</param>
        /// <param name="source">source 'dataIL'</param>
        /// <param name="target">target 'dataIL'</param>
        public static void DeriveSigmoid_any_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> source,
                ArrayView2D<double, Stride2D.DenseX> target
            )
        {
            target[ index.X, index.Y ] =
                        source[ index.X, index.Y ] *
                        ( 1 - source[ index.X, index.Y ] );

        }   // end: DeriveSigmoid_instance_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: derives the given 'MatrixILGPU'. Makes only sense after 'ToSigmoid'.
        /// </summary>
        /// <param name="sigMatrix">input 'MatrixILGPU'</param>
        /// <returns>sigmoid derived 'MatrixILGPU'</returns>
        public static MatrixILGPU DeriveSigmoid( MatrixILGPU sigMatrix )
        {
            MatrixILGPU target = new(sigMatrix.sizeX, sigMatrix.sizeY, 0);

            actionDeriveSigmoid_any(
                sigMatrix.dataIl.Extent.ToIntIndex(),
                sigMatrix.dataIl,
                target.dataIl );

            target.data = target.dataIl.GetAsArray2D();

            return ( target );

        }   // end: DeriveSigmoid

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: derives the given 'MatrixILGPU'. 
        /// Makes only sense after 'ToSigmoid'.
        /// Delivers into target 'MatrixILGPU' ( best speed ).
        /// </summary>
        /// <param name="sigMatrix">input 'MatrixILGPU'</param>
        /// <param name="target">sigmoid derived 'MatrixILGPU'</param>
        public static void DeriveSigmoid( MatrixILGPU sigMatrix, MatrixILGPU target )
        {
            if ( ( sigMatrix.sizeX != target.sizeX )
                    || ( sigMatrix.sizeY != target.sizeY ) )
                throw new ArgumentException(
                    "MatrixILGPU.DeriveSigmoid: incompatible sizes of the two matrices, Abort!",
                    "( ( sigMatrix.sizeX != target.sizeX )\r\n" +
                    "|| ( sigMatrix.sizeY != target.sizeY ) )" );

            actionDeriveSigmoid_any(
                sigMatrix.dataIl.Extent.ToIntIndex(),
                sigMatrix.dataIl,
                target.dataIl );

        }   // end: DeriveSigmoid

        // ----------------------------------------------       MS_SUM

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: root out of the elemental's sum ( mean square sum ) 
        /// for the error calculation.
        /// </summary>
        /// <returns>the absolute value of the error</returns>
        public double MS_Sum( )
        {
            double sum = 0;
            SynchronizeCPU();
            for ( int posX = 0; posX < sizeX; posX++ )
                for ( int posY = 0; posY < sizeY; posY++ )
                    sum += data[ posX, posY ] * data[ posX, posY ];

            return ( sum );

        }   // end: MS_Sum

        /// <summary>
        /// ILGPU: kernel for the function
        /// </summary>
        /// <param name="index">position in 'MatrixILGPU'</param>
        /// <param name="matrix">source 'dataIL'</param>
        /// <param name="sum">mean square sum</param>
        public static void MeanSquare_any_Kernel(
                Index2D index,
                ArrayView2D<double, Stride2D.DenseX> matrix,
                double sum
            )
        {
            sum += matrix[ index.X, index.Y ] * matrix[ index.X, index.Y ];

        }   // end: MeanSquare_any_Kernel

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Root out of the elemental's sum ( mean square sum ) 
        /// for the error calculation.
        /// </summary>
        /// <param name="matrixILGPU">source 'MatrixILGPU'</param>
        /// <returns>the absolute value of the error</returns>

        public static double MS_Sum( MatrixILGPU matrixILGPU )
        {
            double sum = 0;

            actionMeanSquare_any(
                matrixILGPU.dataIl.Extent.ToIntIndex(),
                matrixILGPU.dataIl,
                sum );
            accelerator.Synchronize();

            sum = Math.Sqrt(sum);
            return ( sum );

        }   // end: MS_Sum

        /// <summary>
        /// <para>
        /// ILGPU: this function calls the 'Action' for the needed kernel.
        /// Special with 'static': you use the given instances from
        /// the parameters.
        /// </para>
        /// in terms of content: Root out of the elemental's sum ( mean square sum ) 
        /// for the error calculation.
        /// Delivered to the target ( best speed ).
        /// </summary>
        /// <param name="matrixILGPU">source 'MatrixILGPU'</param>
        /// <param name="sum">the result</param>
        public static void MS_Sum( MatrixILGPU matrixILGPU, double sum )
        {
            sum = 0;

            actionMeanSquare_any(
                matrixILGPU.dataIl.Extent.ToIntIndex(),
                matrixILGPU.dataIl,
                sum );
            accelerator.Synchronize();

            sum = Math.Sqrt(sum);

        }   // end: MS_Sum

        // ---------------------------------------      Synchronize's

        /// <summary>
        /// For the speed you have to synchronize manually.
        /// </summary>
        public void SynchronizeCPU()
        {
            dataIl.CopyToCPU( data );

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually.
        /// </summary>
        /// <param name="matrix">data to be treated</param>
        public static void SynchronizeCPU( MatrixILGPU matrix )
        {
            matrix.dataIl.CopyToCPU( matrix.data );

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually.
        /// </summary>
        public void SynchronizeGPU()
        {
            dataIl.CopyFromCPU( data );

        }   // end: SynchronizeGPU

        /// <summary>
        /// For the speed you have to synchronize manually.
        /// </summary>
        /// <param name="matrix">data to be treated</param>
        public static void SynchronizeGPU( MatrixILGPU matrix )
        {
            matrix.dataIl.CopyFromCPU( matrix.data );

        }   // end: SynchronizeGPU


        // ---------------------------------------      input/output helpers

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function produces a [ doubles.Length, 1 ]-'MatrixILGPU'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <returns>the new 'MatrixILGPU'</returns>
        public static MatrixILGPU FromArray( double[] doubles )
        {
            MatrixILGPU temp = new(doubles.Length, 1, 0);
            for ( int pos = 0; pos < doubles.Length; pos++ )
                temp.data[ pos, 0 ] = doubles[ pos ];
            temp.SynchronizeGPU();

            return ( temp );

        }   // end: FromArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function targets a [ doubles.Length, 1 ]-'MatrixILGPU'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <param name="target">target 'MatrixILGPU'</param>
        public static void FromArray( double[] doubles, MatrixILGPU target )
        {
            if ( doubles.Length != target.sizeX )
                throw new ArgumentException(
                    "MatrixILGPU:FromArray -> incompatible size of the target matrix, Abort!",
                    "( doubles.Length != target.sizeX )" );

            for ( int pos = 0; pos < doubles.Length; pos++ )
                target.data[ pos, 0 ] = doubles[ pos ];
            target.SynchronizeGPU();

        }   // end: FromArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function produces a [ 1, doubles.Length ]-Transpose-'MatrixILGPU'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <returns>the new 'MatrixILGPU'</returns>
        public static MatrixILGPU FromArrayTranspose( double[] doubles )
        {
            MatrixILGPU temp = new(1, doubles.Length, 0);
            for ( int pos = 0; pos < doubles.Length; pos++ )
                temp.data[ 0, pos ] = doubles[ pos ];
            temp.SynchronizeGPU( );


            return ( temp );

        }   // end: FromArrayTranspose

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// This function targets a [ 1, doubles.Length ]-Transpose-'MatrixILGPU'
        /// </para>
        /// </summary>
        /// <param name="doubles">input field</param>
        /// <returns></returns>
        /// <param name="target">the target 'MatrixILGPU'</param>
        public static void FromArrayTranspose( double[] doubles, MatrixILGPU target )
        {
            if ( doubles.Length != target.sizeY )
                throw new ArgumentException(
                    "MatrixILGPU:FromArrayTranspose -> incompatible size of the target matrix, Abort!",
                    "( doubles.Length != target.sizeY )" );

            for ( int pos = 0; pos < doubles.Length; pos++ )
                target.data[ 0, pos ] = doubles[ pos ];
            target.SynchronizeGPU();

        }   // end: FromArrayTranspose

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the internal 'MatrixILGPU' into a field.
        /// </para>
        /// </summary>
        /// <returns>result field</returns>
        public double[] ToArray( )
        {
            SynchronizeCPU();
            
            double[] temp = new double[sizeX * sizeY];
            for ( int posY = 0; posY < sizeY; posY++ )
                for ( int posX = 0; posX < sizeX; posX++ )
                    temp[ ( posY * sizeX ) + posX ] =
                        data[ posX, posY ];

            return ( temp );

        }   // end: ToArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the given 'MatrixILGPU' into a field.
        /// </para>
        /// </summary>
        /// <param name="matrix">source 'MatrixILGPU'</param>
        /// <returns>result field</returns>
        public static double[] ToArray( MatrixILGPU matrix )
        {
            matrix.SynchronizeCPU();

            double[] temp = new double[ matrix.sizeX * matrix.sizeY ];
            for ( int posY = 0; posY < matrix.sizeY; posY++ )
                for ( int posX = 0; posX < matrix.sizeX; posX++ )
                    temp[ ( posY * matrix.sizeX ) + posX ] =
                        matrix.data[ posX, posY ];

            return ( temp );

        }   // end: ToArray

        /// <summary>
        /// Helper function to for example convert input data into network data.
        /// <para>
        /// Writes the data of the given 'MatrixILGPU' into a target field.
        /// </para>
        /// </summary>
        /// <param name="matrix">source 'MatrixILGPU'</param>
        /// <param name="target">target field</param>
        public static void ToArray( MatrixILGPU matrix, double[] target )
        {
            if ( ( matrix.sizeX * matrix.sizeY ) != target.Length )
                throw new ArgumentException(
                    "MatrixILGPU.ToArray: element count of Matrix and array must be equal, Abort!",
                    "( ( matrix.sizeX * matrix.sizeY ) != target.Length )" );

            matrix.SynchronizeCPU();

            double[] temp = new double[ matrix.sizeX * matrix.sizeY ];
            for ( int posY = 0; posY < matrix.sizeY; posY++ )
                for ( int posX = 0; posX < matrix.sizeX; posX++ )
                    temp[ ( posY * matrix.sizeX ) + posX ] =
                        matrix.data[ posX, posY ];

        }   // end: ToArray

        // ----------------------------------------------       file functions

        /// <summary>
        /// Saves the 'MatrixILGPU' in its own file ( 'public string fileName' !).
        /// </summary>
        public void SaveMatrixLocal()
        {
            using var stream = File.Open( fileName, FileMode.Create );
            using ( var writer = new BinaryWriter( stream ) )
                SaveDataToWriter( writer );
            stream.Flush( );

        }   // end: SaveMatrixLocal

        /// <summary>
        /// a traditional save routine ( binary )
        /// </summary>
        /// <param name="writer">given 'BinaryWriter'</param>
        public void SaveDataToWriter( BinaryWriter writer )
        {
            SynchronizeCPU( );

            writer.Write( sizeX );
            writer.Write( sizeY );
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    writer.Write( data[ posX, posY ] );

                }

            }

        }   // end: SaveDataToWriter

        /// <summary>
        /// Loads the 'MatrixILGPU' from its own file ( 'public string fileName' !).
        /// </summary>
        public void LoadMatrixLocal( )
        {
            using var stream = File.Open( fileName, FileMode.Open );
            using var reader = new BinaryReader( stream );
            LoadDataFromReader( reader );

        }   // end: LoadMatrixLocal

        /// <summary>
        /// A traditional load routine ( binary ).
        /// </summary>
        /// <param name="reader">given 'BinaryReader'</param>
        public void LoadDataFromReader( BinaryReader reader )
        {
            sizeX = reader.ReadInt32();
            sizeY = reader.ReadInt32();
            data = new double[ sizeX, sizeY ];
            for ( int posX = 0; posX < sizeX; posX++ )
            {
                for ( int posY = 0; posY < sizeY; posY++ )
                {
                    data[ posX, posY ] = reader.ReadDouble();

                }

            }
            // allocate the dataobject on the GPU
            AllocateGpu( );

            SynchronizeGPU( );

        }   // end: LoadDataFromReader

    }   // end: class MatrixILGPU

}   // end: namespace MatrixFFN.Tools

